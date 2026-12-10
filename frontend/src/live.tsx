import { screenPreview } from "./screen-preview";
import { Button } from "./button";
import { useEffect, useRef, useState } from "react";
import { Results, type Output } from "./views";
import { base } from "./api";
export function Live() {
  const ref = useRef<HTMLVideoElement>(null),
    stop = useRef(() => {}),
    pause = useRef(false),
    togglePreview = useRef(() => {}),
    epoch = useRef(0),
    generation = useRef(0);
  const [state, S] = useState("Готов"),
    [audio, A] = useState(false),
    [active, B] = useState(false),
    [data, D] = useState<Output & { offset: number }>();
  const [frame, setFrame] = useState<{ image: string; mapped: boolean }>();
  const [previewError, setPreviewError] = useState(false);
  useEffect(
    () => () => {
      generation.current++;
      stop.current();
    },
    [],
  );
  async function start() {
    const n = ++generation.current;
    let stream: MediaStream | undefined,
      ws: WebSocket | undefined,
      rec: MediaRecorder | undefined,
      timer = 0,
      busy = false,
      closed = false;
    let closePreview = () => {};
    function finish(reason = "Остановлено") {
      if (closed) return;
      closed = true;
      clearTimeout(timer);
      closePreview();
      togglePreview.current = () => {};
      if (rec?.state === "recording") rec.stop();
      ws?.close();
      stream?.getTracks().forEach((t) => t.stop());
      if (generation.current === n) {
        setFrame(undefined);
        setPreviewError(false);
        B(false);
        S(reason);
        A(false);
        if (ref.current) ref.current.srcObject = null;
      }
    }
    stop.current = () => finish();
    B(true);
    D(undefined);
    pause.current = false;
    S("Выберите источник");
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: true,
      });
      if (closed || n !== generation.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      ref.current!.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => finish();
      A(!!stream.getAudioTracks().length);
      stream.getAudioTracks().forEach((t) => (t.onended = () => A(false)));
      const origin = performance.now();
      ws = new WebSocket(
        (location.protocol === "https:" ? "wss://" : "ws://") +
          location.host +
          base +
          "/live/" +
          crypto.randomUUID(),
      );
      ws.onclose = () => finish("Соединение закрыто. Запустите снова.");
      ws.onerror = () => finish("Ошибка WebSocket");
      ws.onmessage = (e) => {
        const r = JSON.parse(e.data);
        if (r.error) {
          finish(r.error);
          return;
        }
        D(r);
        busy = false;
      };
      function record() {
        if (closed) return;
        if (pause.current || busy) {
          timer = window.setTimeout(record, 200);
          return;
        }
        try {
          const segment = epoch.current;
          const offset = (performance.now() - origin) / 1000;
          rec = new MediaRecorder(stream!, { mimeType: "video/webm" });
          rec.onerror = () => finish("Ошибка записи");
          rec.ondataavailable = (e) => {
            if (
              closed ||
              segment !== epoch.current ||
              pause.current ||
              !e.data.size
            )
              return;
            if (e.data.size > 16 * 1024 * 1024) {
              finish("Слишком большой фрагмент");
              return;
            }
            busy = true;
            ws!.send(JSON.stringify({ offset }));
            ws!.send(e.data);
          };
          rec.onstop = record;
          rec.start();
          timer = window.setTimeout(() => {
            if (rec?.state === "recording") rec.stop();
          }, 4000);
        } catch (e) {
          finish(String(e));
        }
      }
      ws.onopen = () => {
        S("Идёт захват");
        togglePreview.current = () => {
          closePreview();
          setFrame(undefined);
          setPreviewError(false);
          if (!pause.current && !closed) {
            closePreview = screenPreview(
              ref.current!,
              ws!.url.replace("/live/", "/live-preview/"),
              setFrame,
              () => {
                setFrame(undefined);
                setPreviewError(true);
              },
            );
          }
        };
        togglePreview.current();
        record();
      };
    } catch (e) {
      finish(String(e));
    }
  }
  return (
    <>
      <h1>Мониторинг</h1>
      <section>
        <p>
          {state} · Аудио {audio ? "доступно" : "недоступно"}
        </p>
        {frame && (
          <img
            className="live-composite"
            src={frame.image}
            data-mapped={frame.mapped}
            alt="Трансляция экрана с анализом лица"
          />
        )}
        {previewError && <p role="alert">Тепловая карта недоступна.</p>}
        <video
          style={
            frame
              ? {
                  position: "absolute",
                  width: 1,
                  height: 1,
                  opacity: 0,
                  pointerEvents: "none",
                }
              : undefined
          }
          autoPlay
          muted
          playsInline
          ref={ref}
          className="bg-black aspect-video rounded-lg"
        />
        <Button disabled={active} onClick={start}>
          Выбрать экран и начать
        </Button>
        <Button
          disabled={!active}
          onClick={() => {
            epoch.current++;
            pause.current = !pause.current;
            togglePreview.current();
            S(pause.current ? "Пауза" : "Идёт захват");
          }}
        >
          {pause.current ? "Продолжить" : "Пауза"}
        </Button>
        <Button disabled={!active} onClick={() => stop.current()}>
          Стоп
        </Button>
        <p>
          Во время паузы предпросмотр остаётся активным. Анализируются отдельные
          фрагменты по 4 с с перерывами на обработку. ID лиц действуют внутри
          фрагмента.
        </p>
      </section>
      {data && (
        <>
          <h2>Фрагмент с {data.offset.toFixed(1)} с</h2>
          <Results data={data} live />
        </>
      )}
    </>
  );
}
