import {
  VideoVisual,
  AudioVisualization,
  Preview,
  AudioVisual,
} from "./visuals";
import { Button } from "./button";
import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate, useParams, Link } from "react-router-dom";
import {
  LineChart,
  Line,
  Tooltip,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";
import { base, get, Row } from "./api";
import { UploadCloud } from "lucide-react";
type Point = {
  start_s: number;
  end_s?: number;
  score: number | null;
  label: string;
  track_id?: number;
  reason_ru?: string;
};
type Channel = {
  label: string;
  status: string;
  report?: {
    previews?: Preview[];
    visualization?: AudioVisual;
    visualization_error?: string;
    windows?: Point[];
    events?: Point[];
    coverage: number;
    conclusion_ru: string;
  };
};
export type Output = {
  audio?: Channel;
  video?: Channel;
  warnings: string[];
  processing_s?: number;
};
export function Results({ data }: { data: Output }) {
  return (
    <>
      {data.processing_s != null && <p>Обработка · {data.processing_s} с</p>}
      {data.warnings.map((w) => (
        <p role="alert" key={w}>
          {w}
        </p>
      ))}
      {(["video", "audio"] as const).map((k) => {
        const c = data[k],
          r = c?.report,
          points = r?.windows || r?.events || [];
        return (
          c && (
            <section key={k}>
              <h2>
                {k === "audio" ? "Анализ аудио" : "Анализ видео"} · {c.label}
              </h2>
              <code>{c.status}</code>
              {r && (
                <>
                  <p>{r.conclusion_ru}</p>
                  {k === "video" && !!r.previews?.length && (
                    <VideoVisual previews={r.previews} />
                  )}
                  {k === "audio" && r.visualization && (
                    <AudioVisualization
                      visual={r.visualization}
                      windows={r.windows || []}
                    />
                  )}
                  {r.visualization_error && (
                    <p role="alert">{r.visualization_error}</p>
                  )}
                  {k === "video" && !r.previews && (
                    <p className="visual-note">
                      Для тепловой карты загрузите файл и выполните новую
                      проверку.
                    </p>
                  )}
                  {k === "video" &&
                    r.previews?.length === 0 &&
                    !r.visualization_error && (
                      <p className="visual-note">
                        Недостаточно непрерывных кадров с лицом для тепловой
                        карты.
                      </p>
                    )}
                  <small>
                    Покрытие {Math.round(100 * r.coverage)}% · Оценка выбранного
                    класса по времени (с)
                  </small>
                  {points.length > 0 && (
                    <>
                      <ResponsiveContainer width="100%" height={165}>
                        <LineChart
                          data={points.filter(
                            (_, i) => i % Math.ceil(points.length / 600) === 0,
                          )}
                        >
                          <XAxis
                            dataKey="start_s"
                            tickFormatter={(v) => Number(v).toFixed(1)}
                          />
                          <YAxis domain={[0, 1]} width={32} />
                          <Tooltip contentStyle={{ background: "#151e29" }} />
                          <Line
                            dataKey="score"
                            stroke="#62e0c3"
                            isAnimationActive={false}
                            dot={{ r: 2 }}
                            strokeWidth={k === "video" ? 0 : 2}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                      <details>
                        <summary>
                          Первые 100 наблюдений · все данные в JSON
                        </summary>
                        {points.slice(0, 100).map((w, i) => (
                          <p key={i}>
                            {w.start_s.toFixed(2)} с　
                            {w.track_id ? "#" + w.track_id : ""} {w.label}　
                            {w.score?.toFixed(3) ?? "—"} {w.reason_ru}
                          </p>
                        ))}
                      </details>
                    </>
                  )}
                </>
              )}
            </section>
          )
        );
      })}
    </>
  );
}
export function Details() {
  const { id } = useParams(),
    navigate = useNavigate(),
    qc = useQueryClient(),
    path = "/analyses/" + id;
  const row = useQuery<Row>({
    queryKey: [path],
    queryFn: () => get(path),
    refetchInterval: (q) =>
      ["running", "queued"].includes(q.state.data?.status || "") ? 1500 : false,
  });
  const done = ["completed", "failed", "timeout"].includes(
    row.data?.status || "",
  );
  const res = useQuery<Output>({
    queryKey: [path, "result"],
    queryFn: () => get(path + "/result"),
    enabled: done,
  });
  return (
    <>
      <Link to="/history">← История</Link>
      <h1>{row.data?.name}</h1>
      <p>
        {row.data?.status} · {row.data?.info.duration?.toFixed(1) ?? "—"} с
      </p>
      {row.data && ["running", "queued"].includes(row.data.status) && (
        <section className="analysis-progress" aria-live="polite">
          <div className="scan-line" />
          <h2>
            {row.data.status === "queued"
              ? "Файл ожидает обработки"
              : "Идёт анализ медиа"}
          </h2>
          <p>
            После обработки появятся графики, кадры и визуализация признаков.
          </p>
        </section>
      )}
      {(row.error || res.error) && (
        <p role="alert">{(row.error || res.error)?.message}</p>
      )}
      {res.data && (
        <>
          <Results data={res.data} />
          <a className="btn" href={base + path + "/report"}>
            JSON
          </a>
          <a className="btn" href={base + path + "/report?format=pdf"}>
            PDF
          </a>
        </>
      )}
      <Button
        onClick={async () => {
          if (confirm("Удалить проверку и результаты?"))
            try {
              await get(path, { method: "DELETE" });
              qc.invalidateQueries({ queryKey: ["list"] });
              navigate("/history");
            } catch (e) {
              alert(String(e));
            }
        }}
      >
        {done ? "Удалить" : "Отменить и удалить"}
      </Button>
    </>
  );
}
export function Media() {
  const [file, F] = useState<File>(),
    [url, U] = useState(""),
    [error, E] = useState(""),
    [progress, P] = useState<number>();
  const navigate = useNavigate();
  useEffect(() => {
    if (file) {
      const src = URL.createObjectURL(file);
      U(src);
      return () => URL.revokeObjectURL(src);
    }
  }, [file]);
  function send() {
    if (!file) return;
    E("");
    P(0);
    const x = new XMLHttpRequest();
    x.open("POST", base + "/analyses?name=" + encodeURIComponent(file.name));
    x.upload.onprogress = (e) => {
      if (e.lengthComputable) P(Math.round((100 * e.loaded) / e.total));
    };
    x.responseType = "json";
    x.onload = () => {
      P(undefined);
      if (x.status === 202) navigate("/history/" + x.response.id);
      else E(String(x.response?.detail || "Ошибка загрузки"));
    };
    x.onerror = () => {
      P(undefined);
      E("Нет соединения");
    };
    x.send(file);
  }
  return (
    <>
      <h1>Анализ файлов</h1>
      <section>
        <label
          className="grid justify-items-center gap-3 p-10 border border-dashed border-slate-600 rounded-xl cursor-pointer"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (progress === undefined) F(e.dataTransfer.files[0]);
          }}
        >
          <UploadCloud size={38} color="#66dfc4" />
          Выберите файл или перетащите его сюда
          <small>Аудио или видео · до 256 МиБ и 10 минут</small>
          <input
            type="file"
            className="sr-only"
            disabled={progress !== undefined}
            accept="audio/*,video/*"
            onChange={(e) => F(e.target.files?.[0])}
          />
        </label>
        {file && (
          <>
            <p>
              {file.name} · {(file.size / 1048576).toFixed(2)} МиБ
            </p>
            {file.type.startsWith("audio") ? (
              <audio controls src={url} />
            ) : (
              <video controls src={url} />
            )}
          </>
        )}
        <Button disabled={!file || progress !== undefined} onClick={send}>
          {progress === undefined
            ? "Запустить анализ"
            : progress + "% · загрузка"}
        </Button>
        {error && <p role="alert">{error}</p>}
      </section>
    </>
  );
}
export { Live } from "./live";
