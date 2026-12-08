import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  NavLink,
  Routes,
  Route,
  Navigate,
  Link,
} from "react-router-dom";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import {
  ShieldCheck,
  LayoutDashboard,
  FileScan,
  Radio,
  History,
  Settings,
  ArrowUpRight,
} from "lucide-react";
import { useState } from "react";
import "./style.css";
import { Media, Details, Live } from "./views";
import { get, Row } from "./api";
const nav = [
  ["dashboard", "Обзор", LayoutDashboard],
  ["media-analysis", "Анализ файлов", FileScan],
  ["live-monitor", "Мониторинг", Radio],
  ["history", "История", History],
  ["settings", "Настройки", Settings],
] as const;
function Journal({ rows, short = false }: { rows: Row[]; short?: boolean }) {
  const [q, Q] = useState(""),
    [status, S] = useState("");
  return (
    <section>
      <h2>{short ? "Последние проверки" : "История проверок"}</h2>
      {!short && (
        <div className="flex flex-wrap gap-2">
          <input
            placeholder="Поиск по имени"
            value={q}
            onChange={(e) => Q(e.target.value)}
          />
          <select aria-label="Статус" onChange={(e) => S(e.target.value)}>
            <option value="">Все статусы</option>
            {[...new Set(rows.map((r) => r.status))].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </div>
      )}
      {!rows.length && <p>Проверок пока нет</p>}
      {rows
        .filter(
          (r) =>
            r.name.toLowerCase().includes(q.toLowerCase()) &&
            (!status || r.status === status),
        )
        .slice(0, short ? 5 : undefined)
        .map((r) => (
          <Link className="row" key={r.id} to={"/history/" + r.id}>
            <strong>{r.name}</strong>
            <small>{new Date(r.created).toLocaleString()}</small>
            <code>{r.status}</code>
            <ArrowUpRight size={17} />
          </Link>
        ))}
    </section>
  );
}
function App() {
  const rows = useQuery<Row[]>({
    queryKey: ["list"],
    queryFn: () => get("/analyses"),
    refetchInterval: 4000,
  });
  const models = useQuery<Record<string, string>>({
    queryKey: ["models"],
    queryFn: () => get("/models/status"),
    refetchInterval: 10000,
  });
  const states = (
    <section>
      <h2>Состояние моделей</h2>
      {Object.entries(models.data || {}).map(([k, v]) => (
        <div className="row" key={k}>
          <strong>
            {k === "audio" ? "WavLM · Аудио" : "EfficientNet · Видео"}
          </strong>
          <code className={v === "loaded" ? "text-teal-300" : "text-amber-300"}>
            {v}
          </code>
        </div>
      ))}
    </section>
  );
  return (
    <>
      <aside>
        <h2>
          <ShieldCheck color="#56e4c6" /> AI Sentinel
        </h2>
        <nav>
          {nav.map(([url, label, Icon]) => (
            <NavLink key={url} to={"/" + url}>
              <Icon size={18} />
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main>
        <header>AI SENTINEL　 /　 ЛАБОРАТОРИЯ МЕДИА</header>
        {(rows.error || models.error) && <p role="alert">API недоступен</p>}
        <Routes>
          <Route
            path="/dashboard"
            element={
              <>
                <h1>Обзор</h1>
                <div className="grid md:grid-cols-2 gap-4">
                  <section>
                    <small>Всего проверок</small>
                    <h1>{rows.data?.length ?? "—"}</h1>
                    <Link className="btn" to="/media-analysis">
                      Новая проверка <ArrowUpRight size={16} />
                    </Link>
                  </section>
                  {states}
                </div>
                {Object.values(models.data || {}).some((v) =>
                  v.includes("missing"),
                ) && (
                  <p role="alert">
                    Не найдены файлы моделей. Проверьте каталог checkpoints.
                  </p>
                )}
                <Journal rows={rows.data || []} short />
              </>
            }
          />
          <Route path="/history" element={<Journal rows={rows.data || []} />} />
          <Route path="/history/:id" element={<Details />} />
          <Route path="/media-analysis" element={<Media />} />
          <Route path="/live-monitor" element={<Live />} />
          <Route
            path="/settings"
            element={
              <>
                <h1>Настройки сервера</h1>
                {states}
                <section>
                  Лимит файла 256 МиБ · до 10 минут. Исходники удаляются после
                  обработки. Устройство задаётся переменной DEVICE.
                </section>
              </>
            }
          />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
        <footer>
          Оценки моделей не доказывают подделку или подлинность записи.
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <QueryClientProvider
    client={new QueryClient({ defaultOptions: { queries: { retry: 1 } } })}
  >
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </QueryClientProvider>,
);
