// Send the next captured frame only after the previous composite is displayed.
export function screenPreview(
  video: HTMLVideoElement,
  url: string,
  display: (frame: { image: string; mapped: boolean }) => void,
  unavailable: () => void,
) {
  const socket = new WebSocket(url);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  let timer = 0,
    closed = false;
  function send() {
    if (closed || socket.readyState !== WebSocket.OPEN) return;
    if (!video.videoWidth || !video.videoHeight || video.readyState < 2) {
      timer = window.setTimeout(send, 50);
      return;
    }
    const scale = Math.min(
      1,
      720 / Math.max(video.videoWidth, video.videoHeight),
    );
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    ctx!.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!closed && socket.readyState === WebSocket.OPEN) {
          if (blob) socket.send(blob);
          else socket.close();
        }
      },
      "image/jpeg",
      0.82,
    );
  }
  socket.onopen = send;
  socket.onmessage = (event) => {
    if (closed) return;
    display(JSON.parse(event.data));
    timer = window.setTimeout(send, 100);
  };
  socket.onclose = () => {
    if (!closed) unavailable();
  };
  return () => {
    closed = true;
    clearTimeout(timer);
    socket.close();
  };
}
