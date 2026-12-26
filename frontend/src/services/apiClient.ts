const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';
const API_ROOT = API_BASE.replace(/\/v1\/?$/, '');

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = 'API_ERROR') {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function getStoredTokens() {
  return {
    accessToken: localStorage.getItem('vm_access_token'),
    refreshToken: localStorage.getItem('vm_refresh_token'),
  };
}

export function setStoredTokens(accessToken: string, refreshToken: string) {
  localStorage.setItem('vm_access_token', accessToken);
  localStorage.setItem('vm_refresh_token', refreshToken);
}

export function clearStoredTokens() {
  localStorage.removeItem('vm_access_token');
  localStorage.removeItem('vm_refresh_token');
}

async function tryRefreshToken(): Promise<string | null> {
  const { refreshToken } = getStoredTokens();
  if (!refreshToken) return null;
  try {
    const res = await fetch(`${API_BASE}/auth/refresh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ refresh_token: refreshToken }),
    });
    if (!res.ok) {
      clearStoredTokens();
      return null;
    }
    const data = await res.json();
    setStoredTokens(data.access_token, data.refresh_token);
    return data.access_token;
  } catch {
    return null;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  retryOnAuth = true
): Promise<T> {
  const { accessToken } = getStoredTokens();
  const headers = new Headers(options.headers || {});
  if (accessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${accessToken}`);
  }
  if (!(options.body instanceof FormData) && !headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: 'include',
  });

  if (res.status === 401 && retryOnAuth) {
    const newToken = await tryRefreshToken();
    if (newToken) {
      return apiFetch<T>(path, options, false);
    }
  }

  const text = await res.text();
  let json: Record<string, unknown> = {};
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    json = { message: text };
  }

  if (!res.ok) {
    const errObj = json.error as { message?: string; code?: string } | undefined;
    const msg = errObj?.message || (json.message as string) || `Request failed (${res.status})`;
    const code = errObj?.code || `HTTP_${res.status}`;
    throw new ApiError(msg, res.status, code);
  }

  return json as T;
}

export async function apiRootFetch<T>(
  path: string,
  options: RequestInit = {},
  retryOnAuth = true
): Promise<T> {
  const { accessToken } = getStoredTokens();
  const headers = new Headers(options.headers || {});
  if (accessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${accessToken}`);
  }
  if (!(options.body instanceof FormData) && !headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(`${API_ROOT}${path}`, { ...options, headers, credentials: 'include' });
  if (res.status === 401 && retryOnAuth) {
    const newToken = await tryRefreshToken();
    if (newToken) return apiRootFetch<T>(path, options, false);
  }
  const text = await res.text();
  let json: Record<string, unknown> = {};
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    json = { message: text };
  }
  if (!res.ok) {
    const errObj = json.error as { message?: string; code?: string } | undefined;
    throw new ApiError(errObj?.message || (json.message as string) || `Request failed (${res.status})`, res.status, errObj?.code || `HTTP_${res.status}`);
  }
  return json as T;
}

export { API_BASE, API_ROOT };
