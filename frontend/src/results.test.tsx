import { it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Results } from "./views";
it("keeps UNKNOWN separate from positive detections", () => {
  const html = renderToStaticMarkup(
    <Results
      data={{
        audio: { status: "absent", label: "UNKNOWN" },
        video: { status: "completed", label: "DEEPFAKE" },
        warnings: ["no audio"],
      }}
    />,
  );
  expect(html).toContain("Анализ аудио · UNKNOWN");
  expect(html).toContain("Анализ видео · DEEPFAKE");
  expect(html).toContain("no audio");
  expect(html).not.toContain("100%");
});

it("flags synthesized speech in a video with a LIVE image", () => {
  const html = renderToStaticMarkup(
    <Results
      data={{
        warnings: [],
        audio: { status: "completed", label: "TTS" },
        video: { status: "completed", label: "LIVE" },
      }}
    />,
  );
  expect(html).toContain("Совместная проверка");
  expect(html).toContain("Аудиомодель отметила признаки синтеза речи.");
  expect(html).not.toContain("признаки изменения лица");
});

it("counts fresh face windows and excludes repeated frame labels from the video graph", () => {
  const events = [
    { start_s: 0.5, track_id: 1, label: "LIVE", score: 0.9, window_score: 0.1 },
    { start_s: 0.6, track_id: 1, label: "LIVE", score: 0.9 },
    { start_s: 0.8, track_id: 1, label: "DEEPFAKE", score: 0.6, window_score: 0.8 },
  ];
  const render = (rows: typeof events) => renderToStaticMarkup(
    <Results data={{ warnings: [], video: { status: "completed", label: "UNKNOWN",
      report: { events: rows, coverage: 1, conclusion_ru: "" } } }} />,
  );
  expect(render(events)).toContain("Оценка DEEPFAKE по окнам лица (всего 2)");
  expect(render([events[1]])).toContain("Оценка выбранного класса");
});
