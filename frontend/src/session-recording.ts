export function createRecorder(stream: MediaStream) {
  const mimeType = [
    "video/webm;codecs=vp8,pcm",
    "video/webm;codecs=vp8,opus",
    "video/webm",
    "video/mp4",
  ].find((type) => MediaRecorder.isTypeSupported(type));
  return new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2500000 });
}

// A single container preserves timestamps and the final partial segment.
// Live fragments are separate files and can be dropped under load.
export function recordSession(stream: MediaStream, limitReached: () => void) {
  const recorder = createRecorder(stream);
  const parts: Blob[] = [];
  let size = 0;
  let remaining = 599000;
  let started = performance.now();
  let timer = 0;
  let failed = false;
  const file = new Promise<File | undefined>((resolve) => {
    recorder.ondataavailable = ({ data }) => {
      if (!data.size) return;
      parts.push(data);
      size += data.size;
      if (size >= 250 * 1024 * 1024) limitReached();
    };
    recorder.onerror = () => {
      failed = true;
      limitReached();
    };
    recorder.onstop = () => {
      clearTimeout(timer);
      const type = parts[0]?.type || recorder.mimeType;
      const extension = type.startsWith("video/mp4") ? "mp4" : "webm";
      const stamp = new Date().toLocaleString("ru-RU").replaceAll(":", "-");
      resolve(
        size && !failed
          ? new File(parts, `Мониторинг ${stamp}.${extension}`, { type })
          : undefined,
      );
      parts.length = 0;
    };
  });
  recorder.start(1000);
  timer = window.setTimeout(limitReached, remaining);
  return {
    pause() {
      if (recorder.state !== "recording") return;
      clearTimeout(timer);
      remaining -= performance.now() - started;
      recorder.pause();
    },
    resume() {
      if (recorder.state !== "paused") return;
      recorder.resume();
      started = performance.now();
      timer = window.setTimeout(limitReached, remaining);
    },
    stop() {
      clearTimeout(timer);
      if (recorder.state !== "inactive") recorder.stop();
      return file;
    },
  };
}
