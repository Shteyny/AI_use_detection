import {
  VideoVisual,
  HeatmapPlayer,
  TimedMap,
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
  window_score?: number;
  label: string;
  track_id?: number;
  reason_ru?: string;
};
type Channel = {
  label: string;
  status: string;
  report?: {
    heatmaps?: TimedMap[];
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
export function Results({ data, live = false }: { data: Output; live?: boolean }) {
  const findings = [
    data.video?.label === "DEEPFAKE" && "Видеомодель отметила признаки изменения лица.",
    data.audio?.label === "TTS" && "Аудиомодель отметила признаки синтеза речи.",
  ].filter(Boolean);
  return (
    <>
      {data.audio &&
        data.video &&
        data.audio.status !== "absent" &&
        data.video.status !== "absent" && (
          <section>
            <h2>Совместная проверка</h2>
            <p>
              Изображение · {data.video.label}. Звуковая дорожка ·{" "}
              {data.audio.label}.
            </p>
            <strong>
              {findings.length
                ? findings.join(" ")
                : data.video.label === "LIVE" && data.audio.label === "LIVE"
                  ? "Обе модели классифицировали материал как LIVE"
                  : "Недостаточно данных для полного вывода"}
            </strong>
          </section>
        )}
      {data.processing_s != null && <p>Обработка · {data.processing_s} с</p>}
      {data.warnings.filter((w) => !live || !/^(audio|video): (absent|insufficient_data)$/.test(w)).map((w) => (
        <p role="alert" key={w}>
          {w}
        </p>
      ))}
      {(["video", "audio"] as const).map((k) => {
        const c = data[k],
          r = c?.report,
          points = r?.windows || r?.events || [];
        const windows = k === "video"
          ? points.filter((p) => typeof p.window_score === "number")
          : [];
        const chartPoints = windows.length ? windows : points;
        const hasWindowScores = windows.length > 0;
        return (
          c && !(live && c.status === "absent") && (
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
                  {k === "video" && !live && !r.previews && (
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
                    Покрытие {Math.round(100 * r.coverage)}% ·{" "}
                    {hasWindowScores
                      ? `Оценка DEEPFAKE по окнам лица (всего ${windows.length}). Время в секундах по концу окна.`
                      : "Оценка выбранного класса по времени (с)"}
                  </small>
                  {points.length > 0 && (
                    <>
                      <ResponsiveContainer width="100%" height={165}>
                        <LineChart
                          data={chartPoints.filter(
                            (_, i) => i % Math.ceil(chartPoints.length / 600) === 0,
                          )}
                        >
                          <XAxis
                            type="number"
                            domain={[0, "dataMax"]}
                            dataKey="start_s"
                            tickFormatter={(v) => Number(v).toFixed(1)}
                          />
                          <YAxis domain={[0, 1]} width={32} />
                          <Tooltip contentStyle={{ background: "#151e29" }} />
                          <Line
                            name={hasWindowScores ? "Оценка DEEPFAKE" : "Оценка класса"}
                            dataKey={hasWindowScores ? "window_score" : "score"}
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
  const processingVideo =
    row.data?.status === "running" && row.data.info.kinds.includes("video");
  const preview = useQuery<{
    time_s: number;
    image: string;
    mapped: boolean;
  } | null>({
    queryKey: [path, "preview"],
    queryFn: () => get(path + "/preview"),
    enabled: processingVideo,
    refetchInterval: processingVideo ? 150 : false,
    gcTime: 0,
  });
  const res = useQuery<Output>({
    queryKey: [path, "result"],
    queryFn: () => get(path + "/result"),
    enabled: done,
  });
  const { data: last } = useQuery<{ id: string; file: File; recording?: boolean }>({
    queryKey: ["playback-file"],
    enabled: false,
  });
  const [picked, setPicked] = useState<{ id?: string; file: File }>();
  const file =
    picked && picked.id === id
      ? picked.file
      : last && last.id === id
        ? last.file
        : undefined;
  const [source, setSource] = useState("");
  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : "";
    setSource(url);
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [file]);
  const maps = res.data?.video?.report?.heatmaps;
  return (
    <>
      <Link to="/history">← История</Link>
      <h1>{row.data?.name}</h1>
      <p>
        {row.data?.status} · {row.data?.info.duration?.toFixed(1) ?? "—"} с
      </p>
      {last?.recording && last.id === id && source && (
        <section>
          <h2>Запись мониторинга</h2>
          {!maps?.length && <video src={source} controls playsInline />}
          <a className="btn" href={source} download={last.file.name}>Скачать запись</a>
          <p>В истории хранится отчёт. Для повторного просмотра после перезагрузки сохраните видео.</p>
          <Link to="/live-monitor">Новый мониторинг</Link>
        </section>
      )}
      {row.data && ["running", "queued"].includes(row.data.status) && (
        <section className="analysis-progress" aria-live="polite">
          <div className="scan-line" />
          <h2>
            {row.data.status === "queued"
              ? "Файл ожидает обработки"
              : "Идёт анализ медиа"}
          </h2>
          {processingVideo && preview.data ? (
            <figure>
              <img
                src={preview.data.image}
                style={{ width: "100%", maxWidth: 720 }}
                alt="Текущий кадр обработки видео"
              />
              <figcaption>
                {preview.data.time_s.toFixed(2)} с ·{" "}
                {preview.data.mapped ? "Тепловая карта лица" : "Кадр без карты"}
              </figcaption>
            </figure>
          ) : (
            <p>
              {processingVideo
                ? "Ожидаем первый кадр…"
                : "После обработки появится отчёт."}
            </p>
          )}
        </section>
      )}
      {(row.error || res.error) && (
        <p role="alert">{(row.error || res.error)?.message}</p>
      )}
      {res.data && (
        <>
          {!!maps?.length &&
            (source ? (
              <HeatmapPlayer key={source} maps={maps} source={source} />
            ) : (
              <label>
                Для воспроизведения с картой выберите исходный файл{" "}
                {row.data?.name}
                <input
                  type="file"
                  accept="video/*"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f && f.name === row.data?.name)
                      setPicked({ id, file: f });
                    else if (f) alert("Выберите исходный файл этой проверки");
                  }}
                />
              </label>
            ))}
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
  const qc = useQueryClient();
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
      if (x.status === 202) {
        qc.setQueryData(["playback-file"], { id: x.response.id, file });
        navigate("/history/" + x.response.id);
      } else E(String(x.response?.detail || "Ошибка загрузки"));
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
