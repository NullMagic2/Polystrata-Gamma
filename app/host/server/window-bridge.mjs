/** Client for the authenticated native window bridge. */
export function createWindowBridge({ env = process.env, fetcher = fetch } = {}) {
  const base = env.STRATA_SHELL_BRIDGE;
  const token = env.STRATA_SHELL_TOKEN;
  if (!base || !token || !/^http:\/\/127\.0\.0\.1:\d+$/.test(base)) return null;
  async function call(path, method = 'GET', timeoutMs = 120_000, fallback = 'The desktop request failed') {
    const response = await fetcher(`${base}${path}`, { method, headers: { authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(timeoutMs) });
    let body = null;
    try { body = await response.json(); } catch { /* no body */ }
    if (!response.ok) throw Object.assign(new Error(body?.error ?? `${fallback} (${response.status}).`), { status: response.status });
    return body;
  }
  return {
    openHelper: (sessionId, helperId, name) => call(
      `/shell/helper?${new URLSearchParams({ sessionId, helperId, name })}`, 'POST', 10_000,
      'The PolyStrata app could not open the helper window',
    ),
  };
}
