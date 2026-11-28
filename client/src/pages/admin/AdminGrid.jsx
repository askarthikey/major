import { useWebSocket } from '../../contexts/WebSocketContext';
import GridGraph from '../../components/Grid/GridGraph';
import CongestionPanel from '../../components/Grid/CongestionPanel';
import AISafetyStats from '../../components/Grid/AISafetyStats';
import { useGridState, useSimulationStatus } from '../../hooks/api';
import { Card, PageIntro } from '../../components/ui';

export default function AdminGrid() {
  const { isConnected } = useWebSocket();
  const { data: gridState, isLoading: gridLoading, error: gridError } = useGridState();
  const { data: simulationStatus } = useSimulationStatus();
  const safetyStats = {
    isConnected,
    isRunning: simulationStatus?.is_running ?? false,
    stepTimeMs: gridState?.step_time_ms,
    violationsPrevented:
      gridState?.aggregate_stats?.total_violations_prevented ??
      simulationStatus?.total_violations_prevented,
    feasibleRate: gridState?.gate_stats?.feasibility_rate,
  };

  if (gridLoading) {
    return (
      <div className="loading-overlay">
        <div className="spinner"></div>
        <span className="text-muted">Loading Admin Grid...</span>
      </div>
    );
  }

  return (
    <div className="dashboard-grid">
      <PageIntro
        eyebrow="Control room / live"
        title="Grid state"
        description="Watch the feeder breathe in real time. Every trade is measured against the network before it moves."
      />
      {gridError && (
        <div className="alert alert-error">
          Could not load grid state: {gridError.message}
        </div>
      )}
      {gridState && !gridState.converged && (
        <div className="alert alert-error">
          {gridState.error || 'Grid power flow did not converge; the snapshot is unavailable.'}
        </div>
      )}
      <div className="main-grid">
        <div className="flex flex-col gap-lg">
          <AISafetyStats stats={safetyStats} />

          <Card title="Real-time Grid Topology">
            <GridGraph gridState={gridState} role="admin" />
          </Card>

          <Card title="Visual Legend">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-lg">
              <div className="space-y-sm">
                <h4 className="text-xs text-muted uppercase font-bold mb-sm tracking-widest">Bus Voltage</h4>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-emerald-500"></span> Normal (±2%)
                </div>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-amber-500"></span> Warning (±2-4%)
                </div>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-red-500"></span> Violation (±5%+)
                </div>
              </div>
              <div className="space-y-sm">
                <h4 className="text-xs text-muted uppercase font-bold mb-sm tracking-widest">Line Loading</h4>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-emerald-500"></span> Normal (&lt;60%)
                </div>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-amber-500"></span> Warning (60-85%)
                </div>
                <div className="flex items-center gap-sm text-xs text-secondary">
                  <span className="w-2 h-2 rounded-full bg-red-500"></span> Overloaded (&gt;85%)
                </div>
              </div>
            </div>
          </Card>
        </div>

        <div className="flex flex-col gap-lg">
          <CongestionPanel gridState={gridState} />
        </div>
      </div>
    </div>
  );
}
