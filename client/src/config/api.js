const configuredApiUrl = import.meta.env.VITE_API_URL?.trim();

if (!configuredApiUrl) {
  throw new Error('VITE_API_URL must be set in client/.env or the Vercel project settings.');
}

export const API_BASE = configuredApiUrl.replace(/\/+$/, '');

const configuredWebSocketUrl = import.meta.env.VITE_WS_URL?.trim();
export const WEBSOCKET_BASE = configuredWebSocketUrl
  || new URL(API_BASE).origin.replace(/^http/, 'ws');
