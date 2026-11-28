import { useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useAuth } from '../contexts/AuthContext';
import { WebSocketContext } from '../contexts/WebSocketContext';

const MAX_MESSAGES = 200;

function getWebSocketUrl(configuredUrl = import.meta.env.VITE_WS_URL) {
  const defaultUrl = `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}`;
  const url = new URL(configuredUrl || defaultUrl, window.location.href);

  if (url.protocol === 'http:') url.protocol = 'ws:';
  if (url.protocol === 'https:') url.protocol = 'wss:';

  const path = url.pathname.replace(/\/+$/, '');
  if (path.endsWith('/ws/live')) {
    url.pathname = path;
  } else if (path.endsWith('/ws')) {
    url.pathname = `${path}/live`;
  } else {
    url.pathname = `${path}/ws/live`;
  }

  return url.toString();
}

function syncQueryCache(queryClient, message) {
  const data = message?.data || {};

  if (message?.type === 'simulation_step') {
    if (data.grid_state) {
      queryClient.setQueryData(['grid', 'state'], (previous) => ({
        ...previous,
        ...data.grid_state,
        household_states: data.household_states ?? previous?.household_states ?? {},
        profile_source: data.profile_source ?? previous?.profile_source,
        simulation_timestep: data.timestep ?? previous?.simulation_timestep,
        step_time_ms: data.step_time_ms ?? previous?.step_time_ms,
        gate_stats: data.gate_stats ?? previous?.gate_stats,
        aggregate_stats: data.aggregate_stats ?? previous?.aggregate_stats,
      }));
    }
    if (data.simulation_status) {
      queryClient.setQueryData(['simulation', 'status'], data.simulation_status);
    }
    void queryClient.invalidateQueries({ queryKey: ['trades'] });
    void queryClient.invalidateQueries({ queryKey: ['admin', 'stats'] });
    return;
  }

  if (message?.type === 'listing_updated') {
    void queryClient.invalidateQueries({ queryKey: ['listings'] });
  } else if (message?.type === 'bid_updated') {
    void queryClient.invalidateQueries({ queryKey: ['bids'] });
    void queryClient.invalidateQueries({ queryKey: ['listings'] });
  } else if (message?.type === 'trade_updated') {
    if (data.grid_state?.converged) {
      queryClient.setQueryData(['grid', 'state'], (previous) => ({
        ...previous,
        ...data.grid_state,
        household_states: data.grid_state.household_states ?? previous?.household_states ?? {},
        profile_source: data.grid_state.profile_source ?? previous?.profile_source,
        simulation_timestep: data.grid_state.simulation_timestep ?? previous?.simulation_timestep,
        step_time_ms: data.grid_state.step_time_ms ?? previous?.step_time_ms,
        gate_stats: data.grid_state.gate_stats ?? previous?.gate_stats,
        aggregate_stats: data.grid_state.aggregate_stats ?? previous?.aggregate_stats,
      }));
    }
    if (data.grid_state_error) {
      console.error('Grid state could not be updated after trade:', data.grid_state_error);
    }
    void queryClient.invalidateQueries({ queryKey: ['trades'] });
    void queryClient.invalidateQueries({ queryKey: ['admin', 'stats'] });
    void queryClient.invalidateQueries({ queryKey: ['bids'] });
    void queryClient.invalidateQueries({ queryKey: ['listings'] });
  }
}

export function WebSocketProvider({ children }) {
  const queryClient = useQueryClient();
  const { user, loading } = useAuth();
  const userId = user?.id;
  const [connectedSocket, setConnectedSocket] = useState(null);
  const [eventState, setEventState] = useState({ userId: null, lastMessage: null, messages: [] });
  const socketRef = useRef(null);

  useEffect(() => {
    if (loading || !userId) return undefined;

    let disposed = false;
    let reconnectTimeout;
    let socket;

    const connect = () => {
      if (disposed || (socket && [WebSocket.CONNECTING, WebSocket.OPEN].includes(socket.readyState))) {
        return;
      }

      socket = new WebSocket(getWebSocketUrl());
      socketRef.current = socket;

      socket.onopen = () => {
        if (socketRef.current === socket) setConnectedSocket(socket);
      };

      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          setEventState((previous) => ({
            userId,
            lastMessage: message,
            messages: [
              message,
              ...(previous.userId === userId ? previous.messages : []),
            ].slice(0, MAX_MESSAGES),
          }));
          syncQueryCache(queryClient, message);
        } catch (error) {
          console.error('WebSocket message could not be processed:', error);
        }
      };

      socket.onclose = () => {
        if (socketRef.current === socket) {
          socketRef.current = null;
          setConnectedSocket(null);
        }
        if (!disposed) reconnectTimeout = window.setTimeout(connect, 3000);
      };

      socket.onerror = (error) => {
        console.error('WebSocket connection error:', error);
      };
    };

    connect();
    return () => {
      disposed = true;
      window.clearTimeout(reconnectTimeout);
      const currentSocket = socketRef.current;
      socketRef.current = null;
      if (currentSocket) {
        currentSocket.onopen = null;
        currentSocket.onmessage = null;
        currentSocket.onerror = null;
        currentSocket.onclose = null;
        currentSocket.close();
      }
    };
  }, [loading, queryClient, userId]);

  const isConnected = !loading
    && Boolean(userId)
    && connectedSocket?.readyState === WebSocket.OPEN;
  const lastMessage = eventState.userId === userId ? eventState.lastMessage : null;
  const messages = eventState.userId === userId ? eventState.messages : [];

  return (
    <WebSocketContext.Provider value={{ isConnected, lastMessage, messages }}>
      {children}
    </WebSocketContext.Provider>
  );
}
