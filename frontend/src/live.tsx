import { useNavigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { createRecorder, recordSession } from "./session-recording";
import { screenPreview } from "./screen-preview";
import { Button } from "./button";
import { useEffect, useRef, useState } from "react";
import { Results, type Output } from "./views";
import { base, get } from "./api";

type Segment = { offset: number; blob: Blob };
type LiveResult = Output & { offset: number };
const segmentMs = 4250;

export function Live() {
  const video = useRef<HTMLVideoElement>(null);
  const stop = useRef<(discard?: boolean) => void>(() => {});
  const navigate = useNavigate();
  const client = useQueryClient();
  const mounted = useRef(false);
  const [saving, setSaving] = useState(false);
  const [retry, setRetry] = useState<File>();
  const toggle = useRef(() => {});
  const [phase, setPhase] = useState<
    "idle" | "selecting" | "running" | "paused"
  >("idle");
  const [status, setStatus] = useState("Готов");
  const [audio, setAudio] = useState(false);
  const [mic, setMic] = useState(false);
  const [data, setData] = useState<LiveResult>();
  const [skipped, setSkipped] = useState(0);
  const [frame, setFrame] = useState<{ image: string; mapped: boolean }>();
  const [previewError, setPreviewError] = useState(false);
  const active = phase !== "idle";
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      stop.current(true);
    };
  }, []);

  async function submit(file: File) {
    setSaving(true);
    setStatus("Передаём запись на итоговый анализ…");
    try {
      const row = await get(`/analyses?name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        body: file,
      });
      client.invalidateQueries({ queryKey: ["list"] });
      if (!mounted.current) return;
      client.setQueryData(["playback-file"], {
        id: row.id,
        file,
        recording: true,
      });
      navigate("/history/" + row.id);
    } catch (error) {
      setRetry(file);
      setStatus("Не удалось отправить запись. " + String(error));
    } finally {
      setSaving(false);
    }
  }

  async function start(camera: boolean) {
    let closed = false;
    let stream: MediaStream | undefined;
    let closeAnalysis = () => {};
    let session: ReturnType<typeof recordSession> | undefined;
    async function finish(reason = "Остановлено", discard = false) {
      if (closed) return;
      closed = true;
      const recording = session?.stop();
      closeAnalysis();
      stream?.getTracks().forEach((track) => track.stop());
      if (video.current) video.current.srcObject = null;
      setFrame(undefined);
      setPreviewError(false);
      setPhase("idle");
      setStatus(reason);
      setAudio(false);
      if (!recording || discard) return;
      setSaving(true);
      setStatus("Завершаем запись…");
      const file = await recording;
      if (!mounted.current) return;
      if (file) await submit(file);
      else {
        setSaving(false);
        setStatus(
          "Не удалось получить запись. Попробуйте записать более длинный фрагмент.",
        );
      }
    }
    stop.current = (discard) => void finish("Остановлено", discard);
    setData(undefined);
    setRetry(undefined);
    setPhase("selecting");
    setSkipped(0);
    setStatus(camera ? "Подключение камеры" : "Выберите источник");
    try {
      const constraints = {
        width: { ideal: 960, max: 1280 },
        height: { ideal: 540, max: 720 },
        frameRate: { ideal: 12, max: 15 },
      };
      stream = camera
        ? await navigator.mediaDevices.getUserMedia({
            video: constraints,
            audio: mic && {
              echoCancellation: false,
              noiseSuppression: false,
              autoGainControl: false,
            },
          })
        : await navigator.mediaDevices.getDisplayMedia({
            video: constraints,
            audio: true,
          });
      if (closed) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const source = stream;
      const player = video.current!;
      player.srcObject = source;
      source.getVideoTracks()[0].onended = () => finish("Источник отключён");
      setAudio(source.getAudioTracks().length > 0);
      const origin = performance.now();
      function connect() {
        if (closed) return;
        setStatus("Подключение к серверу");
        setPhase("selecting");
        const url = new URL(
          base + "/live/" + crypto.randomUUID(),
          location.href,
        );
        url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
        const ws = new WebSocket(url);
        let stopped = false;
        let recorder: MediaRecorder | undefined;
        let timer = 0;
        let inFlight: number | undefined;
        let pending: Segment | undefined;
        let closePreview = () => {};
        closeAnalysis = () => {
          stopped = true;
          clearTimeout(timer);
          closePreview();
          if (recorder?.state === "recording") recorder.stop();
          ws.close();
          setFrame(undefined);
          setPreviewError(false);
        };
        function send(segment: Segment) {
          if (ws.readyState !== WebSocket.OPEN) return;
          inFlight = segment.offset;
          ws.send(JSON.stringify({ offset: segment.offset }));
          ws.send(segment.blob);
          setStatus("Идёт запись и анализ");
        }
        function record() {
          if (stopped) return;
          try {
            const offset = (performance.now() - origin) / 1000;
            const current = createRecorder(source);
            recorder = current;
            const parts: Blob[] = [];
            current.ondataavailable = (event) => {
              if (!stopped && event.data.size) parts.push(event.data);
            };
            current.onerror = () => {
              if (!stopped) finish("Ошибка записи. Проверьте источник.");
            };
            current.onstop = () => {
              if (stopped) return;
              const blob = new Blob(parts, { type: current.mimeType });
              if (!blob.size || blob.size > 16 * 1024 * 1024) {
                finish(
                  blob.size
                    ? "Слишком большой фрагмент"
                    : "Источник не передал данные",
                );
                return;
              }
              // Keep at most one waiting segment to bound latency on slow machines.
              if (inFlight === undefined) send({ offset, blob });
              else {
                if (pending) setSkipped((count) => count + 1);
                pending = { offset, blob };
              }
              record();
            };
            current.start();
            timer = window.setTimeout(() => {
              if (current.state === "recording") current.stop();
            }, segmentMs);
          } catch {
            finish("Браузер не смог записать источник. Попробуйте Chrome.");
          }
        }
        ws.onclose = () => {
          if (!stopped) finish("Соединение закрыто. Запустите снова.");
        };
        ws.onerror = () => {
          if (!stopped) finish("Сервер мониторинга недоступен");
        };
        ws.onmessage = (event) => {
          if (stopped) return;
          const result = JSON.parse(event.data);
          if (result.error) return finish(result.error);
          if (result.offset !== inFlight) return;
          setData(result);
          inFlight = undefined;
          setStatus("Идёт запись");
          if (pending) {
            send(pending);
            pending = undefined;
          }
        };
        ws.onopen = () => {
          if (stopped) return;
          try {
            if (session) session.resume();
            else session = recordSession(source, () => void finish());
          } catch {
            void finish("Браузер не смог запустить запись.");
            return;
          }
          setPhase("running");
          setStatus("Идёт запись");
          closePreview = screenPreview(
            player,
            ws.url.replace("/live/", "/live-preview/"),
            setFrame,
            () => {
              setFrame(undefined);
              setPreviewError(true);
            },
          );
          toggle.current = () => {
            session?.pause();
            closeAnalysis();
            setData(undefined);
            setStatus("Пауза");
            setPhase("paused");
            toggle.current = connect;
          };
          record();
        };
      }
      source.getAudioTracks().forEach((track) => {
        track.onended = () => {
          if (closed) return;
          setAudio(false);
          finish("Звуковая дорожка отключена. Выберите источник заново.");
        };
      });
      connect();
    } catch (error) {
      finish(
        error instanceof DOMException && error.name === "NotAllowedError"
          ? "Доступ отклонён или выбор отменён"
          : "Не удалось получить видео. Проверьте устройство и разрешения браузера.",
      );
    }
  }

  return (
    <>
      <h1>Мониторинг</h1>
      <section>
        <p role="status">
          {status}
          {active &&
            phase !== "selecting" &&
            (audio ? " · Со звуком" : " · Без звука")}
        </p>
        <div className="flex flex-wrap gap-3 my-3">
          {retry && !saving && (
            <Button onClick={() => submit(retry)}>Повторить отправку</Button>
          )}
          {!active && !saving && (
            <>
              <Button onClick={() => start(false)}>
                Выбрать экран и начать
              </Button>
              <Button onClick={() => start(true)}>Включить камеру</Button>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={mic}
                  onChange={(e) => setMic(e.target.checked)}
                />
                Микрофон для камеры
              </label>
            </>
          )}
          {active && (
            <>
              <Button
                disabled={phase === "selecting"}
                onClick={() => toggle.current()}
              >
                {phase === "paused" ? "Продолжить" : "Пауза"}
              </Button>
              <Button onClick={() => stop.current()}>Стоп</Button>
            </>
          )}
        </div>
        {data && (
          <strong aria-live="polite">
            С {data.offset.toFixed(1)} с · Видео {data.video?.label}
            {data.audio?.status === "completed" &&
              " · Звук " + data.audio.label}
          </strong>
        )}
        {frame && (
          <img
            className="live-composite"
            src={frame.image}
            data-mapped={frame.mapped}
            alt="Трансляция с анализом лица"
          />
        )}
        {previewError && <p role="alert">Тепловая карта недоступна.</p>}
        <video
          autoPlay
          muted
          playsInline
          ref={video}
          className={frame || !active ? "sr-only" : "live-composite"}
        />
        {!saving && phase !== "running" && (
          <p>
            {phase === "paused"
              ? "Предпросмотр включён. Запись и передача новых кадров приостановлены."
              : "После «Стоп» запись без пауз автоматически анализируется целиком. Отчёт сохраняется в истории. Лимит сеанса — 10 минут или 250 МиБ."}
          </p>
        )}
        {frame && (
          <p>
            {frame.mapped
              ? "Тепловая карта показывает вклад областей лица в оценку модели."
              : "Ожидание лица в кадре"}
          </p>
        )}
        {active && skipped > 0 && (
          <p role="alert">Пропущено фрагментов из-за нагрузки: {skipped}</p>
        )}
      </section>
      {data && (
        <>
          <h2>Последний проверенный фрагмент · с {data.offset.toFixed(1)} с</h2>
          <Results data={data} live />
        </>
      )}
    </>
  );
}
