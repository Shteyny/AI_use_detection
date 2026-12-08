export type Row = {
  id: string;
  name: string;
  status: string;
  created: string;
  info: { duration: number | null; kinds: string[] };
};
export const base = "/api/v1";
export async function get(path: string, options?: RequestInit) {
  const r = await fetch(base + path, options);
  if (!r.ok)
    throw Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.status === 204 ? null : r.json();
}
