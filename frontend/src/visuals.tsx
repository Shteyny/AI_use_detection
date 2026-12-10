import { useEffect, useRef, useState } from "react";

export type Preview = {
  time_s: number;
  track_id: number;
  label: string;
  p_deepfake: number;
  has_signal: boolean;
  frame: string;
  face: string;
  overlay: string;
};
export type AudioVisual = {
  spectrogram: string;
  peaks: number[];
  duration_s: number;
};
type Window = { start_s: number; end_s?: number; label: string };

export function VideoVisual({ previews }: { previews: Preview[] }) {
  const [index, setIndex] = useState(0);
  const [heatmap, setHeatmap] = useState(true);
  const selected = previews[Math.min(index, previews.length - 1)];
  if (!selected) return null;
  return (
    <div className="visual-panel">
      <div className="visual-title">
        <h3>Где модель ищет признаки изменения лица</h3>
        <label className="heat-toggle">
          <input
            type="checkbox"
            checked={heatmap}
            onChange={(e) => setHeatmap(e.target.checked)}
          />
          Тепловая карта
        </label>
      </div>
      <div className="frame-grid">
        <figure>
          <img
            src={selected.frame}
            alt={
              "Кадр с выделенным лицом, " + selected.time_s.toFixed(2) + " с"
            }
          />
          <figcaption>
            Кадр · {selected.time_s.toFixed(2)} с · лицо #{selected.track_id}
          </figcaption>
        </figure>
        <figure>
          <img
            className="face-preview"
            src={heatmap ? selected.overlay : selected.face}
            alt={
              heatmap
                ? "Grad-CAM для признаков изменения лица"
                : "Лицо без тепловой карты"
            }
          />
          <figcaption>
            {heatmap
              ? "Grad-CAM · вклад в оценку DEEPFAKE"
              : "Лицо в окне анализа"}
          </figcaption>
        </figure>
      </div>
      <div className="heat-legend">
        <span>Меньший вклад</span>
        <i />
        <span>Больший вклад</span>
      </div>
      <p className="visual-note">
        Тёплые области сильнее поддерживают оценку DEEPFAKE в этом окне. Карта
        показывает чувствительность модели и не устанавливает границы подделки.
        {!selected.has_signal &&
          " В этом кадре положительный вклад отсутствует."}
      </p>
      <div className="snapshot-tabs" aria-label="Кадры анализа">
        {previews.map((item, i) => (
          <button
            key={i}
            aria-pressed={i === index}
            onClick={() => setIndex(i)}
          >
            {item.time_s.toFixed(1)} с
          </button>
        ))}
      </div>
      <p>
        Оценка DEEPFAKE в выбранном окне ·{" "}
        {(selected.p_deepfake * 100).toFixed(1)}%
      </p>
      <small>
        Показан последний из четырёх кадров, выбранных энкодером из окна. Оценка
        окна приведена до сглаживания результатов трекера.
      </small>
    </div>
  );
}

export function AudioVisualization({
  visual,
  windows,
}: {
  visual: AudioVisual;
  windows: Window[];
}) {
  const duration = visual.duration_s || 1;
  return (
    <div className="visual-panel">
      <h3>Сигнал и отмеченные интервалы</h3>
      <svg
        className="waveform"
        viewBox="0 0 1000 100"
        role="img"
        aria-label="Амплитуда аудио и интервалы синтетической речи"
      >
        <rect width="1000" height="100" fill="#101b29" />
        {windows.map((w, i) => (
          <rect
            key={i}
            x={(1000 * w.start_s) / duration}
            y="0"
            width={(1000 * ((w.end_s ?? w.start_s + 2) - w.start_s)) / duration}
            height="100"
            fill={
              w.label === "TTS"
                ? "#ff9c6a"
                : w.label === "UNKNOWN"
                  ? "#718096"
                  : "#62e0c3"
            }
            opacity=".2"
          />
        ))}
        {visual.peaks.map((peak, i) => (
          <line
            key={i}
            x1={(1000 * i) / visual.peaks.length}
            x2={(1000 * i) / visual.peaks.length}
            y1={50 - peak * 46}
            y2={50 + peak * 46}
            stroke="#bcebe0"
            strokeWidth="1.5"
          />
        ))}
      </svg>
      <div className="time-axis">
        <span>0 с</span>
        <span>{duration.toFixed(2)} с</span>
      </div>
      <figure>
        <img
          className="spectrogram"
          src={visual.spectrogram}
          alt="Log-mel спектрограмма записи, время слева направо"
        />
        <figcaption>
          Спектрограмма · время слева направо, частоты снизу вверх
        </figcaption>
      </figure>
      <div className="interval-legend">
        <span className="live-dot">LIVE</span>
        <span className="fake-dot">TTS</span>
        <span className="unknown-dot">UNKNOWN</span>
      </div>
      <p className="visual-note">
        Цвет фона сигнала соответствует решению модели по интервалам. Яркость
        спектрограммы показывает энергию звука.
      </p>
    </div>
  );
}

export type TimedMap = {
  time_s: number;
  end_s?: number;
  image: string;
  track_id: number;
};

export function mapAtTime(maps: TimedMap[], time: number) {
  const index = maps.findIndex((map) => map.time_s > time);
  const map = maps[(index < 0 ? maps.length : index) - 1];
  return map && time < (map.end_s ?? map.time_s + 0.5) ? map : undefined;
}

export function HeatmapPlayer({
  maps,
  source,
}: {
  maps: TimedMap[];
  source: string;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const [map, setMap] = useState<TimedMap>();
  useEffect(() => {
    const video = player.current;
    if (!video || !video.requestVideoFrameCallback) return;
    function frame(_: number, info: VideoFrameCallbackMetadata) {
      setMap(mapAtTime(maps, info.mediaTime));
      callback = video!.requestVideoFrameCallback(frame);
    }
    let callback = video.requestVideoFrameCallback(frame);
    return () => video.cancelVideoFrameCallback(callback);
  }, [source, maps]);
  return (
    <div className="visual-panel">
      <h3>Видео и тепловая карта лица</h3>
      <div className="frame-grid">
        <video
          ref={player}
          controls
          src={source}
          style={{ width: "100%" }}
          onTimeUpdate={(e) => {
            if (typeof e.currentTarget.requestVideoFrameCallback !== "function")
              setMap(mapAtTime(maps, e.currentTarget.currentTime));
          }}
          onSeeked={(e) => setMap(mapAtTime(maps, e.currentTarget.currentTime))}
        />
        {map ? (
          <figure>
            <img
              className="face-preview"
              src={map.image}
              alt="Тепловая карта лица в текущем интервале"
            />
            <figcaption>
              Grad-CAM · лицо #{map.track_id} · {map.time_s.toFixed(2)} с
            </figcaption>
          </figure>
        ) : (
          <p>Для этого момента карта отсутствует.</p>
        )}
      </div>
    </div>
  );
}
