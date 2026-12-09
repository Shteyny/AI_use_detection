import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Results } from "./views";
import { VideoVisual, AudioVisualization } from "./visuals";

describe("analysis visuals", () => {
  it("keeps historical reports readable", () => {
    const html = renderToStaticMarkup(
      <Results
        data={{
          warnings: [],
          video: {
            status: "completed",
            label: "LIVE",
            report: { coverage: 1, conclusion_ru: "Результат", events: [] },
          },
        }}
      />,
    );
    expect(html).toContain("выполните новую проверку");
  });
  it("renders a bounded gallery and explains the heatmap", () => {
    const html = renderToStaticMarkup(
      <VideoVisual
        previews={[
          {
            time_s: 2,
            track_id: 1,
            label: "DEEPFAKE",
            p_deepfake: 0.9,
            has_signal: true,
            frame: "data:image/jpeg;base64,abc",
            face: "data:image/jpeg;base64,def",
            overlay: "data:image/jpeg;base64,ghi",
          },
        ]}
      />,
    );
    expect(html).toContain("90.0%");
    expect(html).toContain("Grad-CAM");
    expect(html).toContain('aria-pressed="true"');
  });
  it("renders silence and an unknown interval without invalid coordinates", () => {
    const html = renderToStaticMarkup(
      <AudioVisualization
        visual={{
          spectrogram: "data:image/jpeg;base64,abc",
          peaks: [0, 0],
          duration_s: 3,
        }}
        windows={[{ start_s: 0, end_s: 2, label: "UNKNOWN" }]}
      />,
    );
    expect(html).not.toContain("NaN");
    expect(html).toContain("UNKNOWN");
  });
});
