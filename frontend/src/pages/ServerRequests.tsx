import React, { useCallback, useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { Alert, Badge, Button, Card, Modal, Table } from 'flowbite-react';
import { RequireSystemAdmin } from '../components/permissions/RequireSystemAdmin';
import { useToast } from '../contexts/ToastContext';
import {
  approveServerRequest,
  listServerRequests,
  rejectServerRequest,
  type ServerRequest,
} from '../api/client';

const STATUS_COLOR: Record<ServerRequest['status'], string> = {
  pending: 'warning',
  approved: 'success',
  rejected: 'failure',
  expired: 'gray',
};

/** The fingerprint in groups of 4, as the host prints it. */
function groupFingerprint(fp: string): string {
  return fp.match(/.{1,4}/g)?.join(' ') ?? fp;
}

function age(iso: string): string {
  const minutes = Math.max(0, Math.round((Date.now() - new Date(/Z$|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + 'Z').getTime()) / 60000));
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return hours < 24 ? `${hours} h` : `${Math.floor(hours / 24)} d`;
}

type Decision = { kind: 'approve' | 'reject'; request: ServerRequest };

export const ServerRequests: React.FC = () => {
  const { requestId } = useParams();
  const focusId = requestId ? Number(requestId) : null;
  const { showToast } = useToast();
  const [rows, setRows] = useState<ServerRequest[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [busy, setBusy] = useState(false);
  const [decisionError, setDecisionError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setRows(await listServerRequests());
      setLoadError(null);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const timer = window.setInterval(load, 10000);
    return () => window.clearInterval(timer);
  }, [load]);

  // The link the host printed opens its request straight away.
  const focused = focusId !== null ? rows.find((r) => r.id === focusId) : undefined;
  useEffect(() => {
    if (focused && focused.status === 'pending' && decision === null) {
      setDecision({ kind: 'approve', request: focused });
    }
    // Only when the request first shows up, not after every poll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focused?.id]);

  const close = () => {
    if (busy) return;
    setDecision(null);
    setDecisionError(null);
  };

  const decide = async () => {
    if (!decision) return;
    setBusy(true);
    setDecisionError(null);
    try {
      const { request, kind } = decision;
      if (kind === 'approve') {
        await approveServerRequest(request.id);
        showToast('success', 'Server approved', `${request.hostname} (${request.ip}) finishes on its own in a few seconds.`);
      } else {
        await rejectServerRequest(request.id);
        showToast('info', 'Request rejected', `${request.hostname} (${request.ip}) was not registered.`);
      }
      setDecision(null);
      await load();
    } catch (e) {
      setDecisionError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const ordered = [...rows].sort((a, b) =>
    a.status === 'pending' && b.status !== 'pending' ? -1 : b.status === 'pending' && a.status !== 'pending' ? 1 : b.id - a.id,
  );

  return (
    <RequireSystemAdmin>
      <div>
        <div className="mb-6">
          <h1 className="text-3xl font-bold">Server requests</h1>
          <p className="mt-2 text-gray-600 dark:text-gray-400">
            Servers that ran the install script and are waiting to join. Approve only if the key fingerprint
            matches the one the script printed on that server.
          </p>
        </div>

        {loadError && (
          <Alert color="failure" className="mb-4">
            {loadError}
          </Alert>
        )}

        {loading ? (
          <Card>
            <p className="text-gray-600 dark:text-gray-400">Loading server requests...</p>
          </Card>
        ) : ordered.length === 0 ? (
          <Card>
            <p className="text-gray-600 dark:text-gray-400">No server requests yet.</p>
          </Card>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <Table.Head>
                <Table.HeadCell>Name</Table.HeadCell>
                <Table.HeadCell>IP</Table.HeadCell>
                <Table.HeadCell>Port</Table.HeadCell>
                <Table.HeadCell>Key fingerprint</Table.HeadCell>
                <Table.HeadCell>From</Table.HeadCell>
                <Table.HeadCell>Age</Table.HeadCell>
                <Table.HeadCell>Status</Table.HeadCell>
                <Table.HeadCell>
                  <span className="sr-only">Actions</span>
                </Table.HeadCell>
              </Table.Head>
              <Table.Body className="divide-y">
                {ordered.map((r) => (
                  <Table.Row
                    key={r.id}
                    className={r.id === focusId ? 'bg-yellow-50 dark:bg-gray-700' : 'bg-white dark:bg-gray-800'}
                  >
                    <Table.Cell className="font-medium">{r.hostname}</Table.Cell>
                    <Table.Cell>{r.ip}</Table.Cell>
                    <Table.Cell>{r.listen_port}</Table.Cell>
                    <Table.Cell className="font-mono text-xs">{groupFingerprint(r.fingerprint).slice(0, 39)}…</Table.Cell>
                    <Table.Cell>{r.source_ip ?? '—'}</Table.Cell>
                    <Table.Cell>{age(r.created_at)}</Table.Cell>
                    <Table.Cell>
                      <Badge color={STATUS_COLOR[r.status]}>{r.status}</Badge>
                      {r.decided_by && <div className="mt-1 text-xs text-gray-500">{r.decided_by}</div>}
                    </Table.Cell>
                    <Table.Cell>
                      {r.status === 'pending' && (
                        <div className="flex gap-2">
                          <Button size="xs" onClick={() => setDecision({ kind: 'approve', request: r })}>
                            Approve
                          </Button>
                          <Button size="xs" color="gray" onClick={() => setDecision({ kind: 'reject', request: r })}>
                            Reject
                          </Button>
                        </div>
                      )}
                    </Table.Cell>
                  </Table.Row>
                ))}
              </Table.Body>
            </Table>
          </div>
        )}

        {focusId !== null && !loading && !focused && !loadError && (
          <Alert color="warning" className="mt-4">
            Request {focusId} was not found.
          </Alert>
        )}

        <Modal show={decision !== null} onClose={close} size="lg">
          <Modal.Header>
            {decision?.kind === 'approve' ? 'Approve server' : 'Reject request'}: {decision?.request.hostname}
          </Modal.Header>
          <Modal.Body>
            {decision && (
              <div className="space-y-3 text-sm">
                <p>
                  <strong>{decision.request.hostname}</strong> · {decision.request.ip} · port {decision.request.listen_port}
                  {decision.request.source_ip ? ` · from ${decision.request.source_ip}` : ''}
                </p>
                <div>
                  <p className="mb-1 text-gray-600 dark:text-gray-400">Key fingerprint (compare with the server's screen):</p>
                  <p className="break-all rounded bg-gray-100 p-2 font-mono dark:bg-gray-700">
                    {groupFingerprint(decision.request.fingerprint)}
                  </p>
                </div>
                {decision.kind === 'approve' ? (
                  <p>
                    This signs a certificate for this key and IP in the <code>{decision.request.group}</code> group. The server picks
                    it up and finishes on its own.
                  </p>
                ) : (
                  <p>Nothing is registered. The server's script stops and can be run again.</p>
                )}
                {decisionError && <Alert color="failure">{decisionError}</Alert>}
              </div>
            )}
          </Modal.Body>
          <Modal.Footer>
            <Button color={decision?.kind === 'approve' ? 'success' : 'failure'} onClick={decide} disabled={busy}>
              {busy ? 'Working...' : decision?.kind === 'approve' ? 'Approve' : 'Reject'}
            </Button>
            <Button color="gray" onClick={close} disabled={busy}>
              Cancel
            </Button>
          </Modal.Footer>
        </Modal>
      </div>
    </RequireSystemAdmin>
  );
};
