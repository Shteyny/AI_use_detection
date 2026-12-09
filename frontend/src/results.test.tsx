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
