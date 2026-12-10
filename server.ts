import express from "express";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

const execFileAsync = promisify(execFile);

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === "production";

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

function pickPrebuiltVoice(gender?: string, preset?: string): string {
  if (gender === "male") {
    if (preset === "short_reel") return "Puck";
    if (preset === "news_anchor") return "Fenrir";
    return "Charon";
  }
  if (preset === "storyteller" || preset === "short_reel") return "Zephyr";
  return "Kore";
}

function getRequestOrigin(req: express.Request): string {
  const proto =
    (req.headers["x-forwarded-proto"] as string | undefined)?.split(",")[0]?.trim() ||
    req.protocol ||
    "http";
  const host =
    (req.headers["x-forwarded-host"] as string | undefined)?.split(",")[0]?.trim() ||
    req.get("host") ||
    `localhost:${PORT}`;
  return `${proto}://${host}`;
}

function hasGeminiKey(): boolean {
  const k = process.env.GEMINI_API_KEY;
  return Boolean(k && k !== "MY_GEMINI_API_KEY");
}

function inferAudioMime(filename?: string, rawMime?: string): string {
  if (rawMime && rawMime !== "application/octet-stream") {
    return rawMime.split(";")[0].trim();
  }
  const lower = (filename || "").toLowerCase();
  if (lower.endsWith(".mp3")) return "audio/mpeg";
  if (lower.endsWith(".wav")) return "audio/wav";
  if (lower.endsWith(".m4a")) return "audio/mp4";
  if (lower.endsWith(".ogg") || lower.endsWith(".opus")) return "audio/ogg";
  if (lower.endsWith(".webm")) return "audio/webm";
  if (lower.endsWith(".flac")) return "audio/flac";
  return "audio/wav";
}

function parseMultipartForm(
  body: Buffer,
  contentType: string
): { fields: Record<string, string>; file?: { data: Buffer; filename: string; mimeType: string } } {
  const boundaryMatch = contentType.match(/boundary=(?:"([^"]+)"|([^;\s]+))/i);
  if (!boundaryMatch) {
    throw new Error("Missing multipart boundary in Content-Type header.");
  }
  const boundaryStr = boundaryMatch[1] || boundaryMatch[2];
  const boundaryBuf = Buffer.from(`--${boundaryStr}`);
  const fields: Record<string, string> = {};
  let parsedFile: { data: Buffer; filename: string; mimeType: string } | undefined;

  let pos = body.indexOf(boundaryBuf);
  while (pos !== -1) {
    pos += boundaryBuf.length;
    if (body[pos] === 45 && body[pos + 1] === 45) break; // -- closing boundary
    if (body[pos] === 13 && body[pos + 1] === 10) pos += 2;

    const headerEnd = body.indexOf(Buffer.from("\r\n\r\n"), pos);
    if (headerEnd === -1) break;

    const headerText = body.subarray(pos, headerEnd).toString("utf8");
    const dataStart = headerEnd + 4;
    const nextBoundary = body.indexOf(boundaryBuf, dataStart);
    if (nextBoundary === -1) break;

    let dataEnd = nextBoundary;
    if (body[dataEnd - 2] === 13 && body[dataEnd - 1] === 10) {
      dataEnd -= 2;
    }
    const partData = body.subarray(dataStart, dataEnd);

    const nameMatch = headerText.match(/name="([^"]+)"/i);
    if (nameMatch) {
      const fieldName = nameMatch[1];
      const filenameMatch = headerText.match(/filename="([^"]*)"/i);
      if (filenameMatch) {
        const ctMatch = headerText.match(/content-type:\s*([^\r\n]+)/i);
        parsedFile = {
          data: partData,
          filename: filenameMatch[1] || "audio.wav",
          mimeType: inferAudioMime(filenameMatch[1], ctMatch?.[1]),
        };
      } else {
        fields[fieldName] = partData.toString("utf8");
      }
    }

    pos = nextBoundary;
  }

  return { fields, file: parsedFile };
}

async function synthesizeGeminiAudio(params: {
  text: string;
  gender?: string;
  preset?: string;
  style?: string;
}): Promise<Buffer> {
  const trimmedText = params.text.trim().slice(0, 1500);
  const voiceName = pickPrebuiltVoice(params.gender, params.preset);
  const cleanStyle =
    params.style && params.style.trim()
      ? params.style.trim()
      : "Clear, natural Khmer pronunciation, steady pace";

  const attempts: Array<{ model: string; delayMs: number }> = [
    { model: "gemini-3.8-flash-lite-tts", delayMs: 0 },
    { model: "gemini-3.8-flash-lite-tts", delayMs: 500 },
    { model: "gemini-3.8-flash-tts", delayMs: 300 },
    { model: "gemini-3.8-flash-tts", delayMs: 800 },
  ];

  let lastError: unknown = null;

  for (const attempt of attempts) {
    if (attempt.delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, attempt.delayMs));
    }
    try {
      const response = await ttsAi.models.generateContent({
        model: attempt.model,
        contents: [
          {
            role: "user",
            parts: [
              {
                text: trimmedText,
                speechMetadata: { style: cleanStyle },
              },
            ],
          },
        ],
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName },
            },
          },
        },
      });

      const parts = response.candidates?.[0]?.content?.parts ?? [];
      const audioPart = parts.find((p) => p.inlineData?.data);
      const base64Audio = audioPart?.inlineData?.data;
      if (!base64Audio) {
        lastError = new Error("No audio payload returned from speech synthesizer.");
        continue;
      }

      const wavBuffer = Buffer.from(base64Audio, "base64");
      if (wavBuffer.length === 0) {
        lastError = new Error("Empty WAV buffer returned from speech synthesizer.");
        continue;
      }

      return wavBuffer;
    } catch (error) {
      lastError = error;
      const msg = error instanceof Error ? error.message : String(error);
      const isTransient =
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("429") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("high demand");
      if (!isTransient) break;
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Failed to synthesize Khmer audio preview.");
}

async function transcribeWithGemini(params: {
  audioBase64: string;
  mimeType: string;
  language?: string;
  outputFormat?: "text" | "srt";
}): Promise<{ text: string; model: string }> {
  const langLabel =
    params.language === "en"
      ? "English"
      : params.language === "auto"
      ? "Khmer (or English if spoken in English)"
      : "Khmer (ភាសាខ្មែរ, preserving exact Khmer script, spelling, and punctuation ។ ៕)";

  const prompt =
    params.outputFormat === "srt"
      ? `Transcribe this audio accurately in ${langLabel}. Output valid SRT subtitle blocks with accurate timestamps (HH:MM:SS,mmm --> HH:MM:SS,mmm). Return only the SRT content with no markdown fences.`
      : `Transcribe this audio verbatim in ${langLabel}. Preserve natural spacing and Khmer punctuation where appropriate. Return only the transcription text without commentary.`;

  const audioPart = {
    inlineData: {
      mimeType: inferAudioMime(undefined, params.mimeType),
      data: params.audioBase64,
    },
  };

  const models = ["gemini-3.5-transcribe", "gemini-4-hydrogen"];
  let lastError: unknown = null;

  for (const model of models) {
    try {
      const response = await ai.models.generateContent({
        model,
        contents: { parts: [audioPart, { text: prompt }] },
      });
      const out = (response.text ?? "").trim();
      if (out) {
        return { text: out, model };
      }
      lastError = new Error(`Empty transcription returned by ${model}.`);
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Audio transcription failed.");
}

async function convertAudioBuffer(
  inputBuffer: Buffer,
  targetFormat: "mp3" | "wav",
  inputExt = ".bin"
): Promise<Buffer> {
  const uid = crypto.randomUUID();
  const safeExt = inputExt.startsWith(".") ? inputExt : `.${inputExt}`;
  const inPath = path.join(os.tmpdir(), `apsara_in_${uid}${safeExt}`);
  const outPath = path.join(os.tmpdir(), `apsara_out_${uid}.${targetFormat}`);
  await fs.promises.writeFile(inPath, inputBuffer);

  try {
    const args =
      targetFormat === "mp3"
        ? ["-y", "-i", inPath, "-vn", "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000", outPath]
        : ["-y", "-i", inPath, "-vn", "-c:a", "pcm_s16le", "-ar", "48000", outPath];
    await execFileAsync("ffmpeg", args, { timeout: 30000 });
    return await fs.promises.readFile(outPath);
  } finally {
    await Promise.all([
      fs.promises.unlink(inPath).catch(() => {}),
      fs.promises.unlink(outPath).catch(() => {}),
    ]);
  }
}

function formatUpstreamError(err: unknown, fallback: string): { status: number; message: string } {
  let message = fallback;
  let status = 502;
  if (err instanceof Error) {
    message = err.message;
    try {
      const parsed = JSON.parse(err.message);
      if (parsed?.error?.message) message = parsed.error.message;
      if (parsed?.error?.code === 503 || parsed?.error?.code === 429) status = 503;
    } catch {
      if (err.message.includes("503") || err.message.includes("UNAVAILABLE")) {
        status = 503;
      }
    }
  }
  return { status, message };
}

async function createApp() {
  const app = express();
  app.set("trust proxy", true);

  app.use((req, res, next) => {
    if (
      req.path.startsWith("/.well-known/") ||
      req.path.startsWith("/api/") ||
      req.path.startsWith("/v1/")
    ) {
      res.setHeader("Access-Control-Allow-Origin", "*");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
      if (req.method === "OPTIONS") {
        res.status(204).end();
        return;
      }
    }
    next();
  });

  app.use(express.json({ limit: "25mb" }));

  const buildDiscoveryPayload = (req: express.Request) => {
    const origin = getRequestOrigin(req);
    const geminiReady = hasGeminiKey();
    return {
      service: "ApsaraVox Studio",
      protocolVersion: "1.0.0",
      mode: "web-bridge",
      baseUrl: origin,
      openaiBaseUrl: `${origin}/v1`,
      localDefaultUrl: "http://127.0.0.1:8765",
      mdnsServiceType: "_apsaravox._tcp.local.",
      capabilities: {
        tts: true,
        stt: true,
        voiceCloning: "local-voxcpm2",
        streaming: false,
      },
      endpoints: {
        discover: `${origin}/.well-known/apsaravox.json`,
        health: `${origin}/api/health`,
        voices: `${origin}/api/catalog`,
        ttsPreview: `${origin}/api/tts/listen`,
        audioConvert: `${origin}/api/audio/convert`,
        sttTranscribe: `${origin}/api/stt/transcribe`,
        openaiSpeech: `${origin}/v1/audio/speech`,
        openaiTranscriptions: `${origin}/v1/audio/transcriptions`,
        openaiModels: `${origin}/v1/models`,
      },
      engines: {
        tts: [
          { id: "gemini-preview", name: "Gemini TTS Preview", available: geminiReady, local: false },
          { id: "voxcpm2", name: "VoxCPM2 23 Apsara Cloner (via Local Server)", available: false, local: true },
        ],
        stt: [
          { id: "gemini", name: "Gemini Audio Transcription (gemini-3.5-transcribe)", available: geminiReady, local: false },
          { id: "whisper", name: "Faster-Whisper (via Local Server / Offline)", available: false, local: true },
          { id: "mms", name: "Meta MMS-1B-All Khmer (via Local Server / Offline)", available: false, local: true },
        ],
      },
    };
  };

  app.get("/.well-known/apsaravox.json", (req, res) => {
    res.json(buildDiscoveryPayload(req));
  });

  app.get("/api/discover", (req, res) => {
    res.json(buildDiscoveryPayload(req));
  });

  app.get("/api/health", (_req, res) => {
    const ready = hasGeminiKey();
    res.json({
      ok: true,
      mode: "local-zero-api-key",
      ttsPreviewReady: ready,
      sttGeminiReady: ready,
    });
  });

  app.get("/api/catalog", (_req, res) => {
    try {
      const assetsDir = path.resolve(__dirname, "public", "assets", "aistudio");
      const voicesManifest = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "voices-manifest_0c1e0dff.json"), "utf-8")
      );
      const voicePresets = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "voice_presets_d9d76a60.json"), "utf-8")
      );
      const sampleStoryboard = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "sample_storyboard_e156eaf0.json"), "utf-8")
      );

      res.json({
        voicesManifest,
        voicePresets,
        sampleStoryboard,
      });
    } catch (error) {
      res.status(500).json({
        error: error instanceof Error ? error.message : "Failed to load unified catalog.",
      });
    }
  });

  app.get("/v1/models", (_req, res) => {
    res.json({
      object: "list",
      data: [
        { id: "gemini-3.5-transcribe", object: "model", owned_by: "apsaravox-cloud" },
        { id: "gemini-3.8-flash-lite-tts", object: "model", owned_by: "apsaravox-cloud" },
        { id: "whisper-large-v3", object: "model", owned_by: "apsaravox-local-required" },
        { id: "mms-1b-all", object: "model", owned_by: "apsaravox-local-required" },
        { id: "voxcpm2", object: "model", owned_by: "apsaravox-local-required" },
      ],
    });
  });

  app.post("/api/tts/listen", async (req, res) => {
    if (!hasGeminiKey()) {
      res.status(503).json({
        error: "Server speech preview key is not available in this environment.",
      });
      return;
    }

    const { text, gender, preset, style, format } = req.body ?? {};
    if (typeof text !== "string" || !text.trim()) {
      res.status(400).json({ error: "Text is required for audio synthesis." });
      return;
    }

    try {
      const wavBuffer = await synthesizeGeminiAudio({
        text,
        gender: typeof gender === "string" ? gender : undefined,
        preset: typeof preset === "string" ? preset : undefined,
        style: typeof style === "string" ? style : undefined,
      });
      if (format === "mp3") {
        const mp3Buffer = await convertAudioBuffer(wavBuffer, "mp3", ".wav");
        res.setHeader("Content-Type", "audio/mpeg");
        res.setHeader("Cache-Control", "no-store");
        res.send(mp3Buffer);
        return;
      }
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "no-store");
      res.send(wavBuffer);
    } catch (error) {
      const { status, message } = formatUpstreamError(
        error,
        "Failed to synthesize Khmer audio preview."
      );
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/audio/convert", async (req, res) => {
    const { audioBase64, targetFormat, sourceExt } = req.body ?? {};
    if (typeof audioBase64 !== "string" || !audioBase64.trim()) {
      res.status(400).json({ error: "audioBase64 payload is required." });
      return;
    }
    if (targetFormat !== "mp3" && targetFormat !== "wav") {
      res.status(400).json({ error: "targetFormat must be 'mp3' or 'wav'." });
      return;
    }
    try {
      const inBuf = Buffer.from(audioBase64.trim(), "base64");
      if (inBuf.length === 0) {
        res.status(400).json({ error: "Decoded audio buffer is empty." });
        return;
      }
      const cleanExt =
        typeof sourceExt === "string" && /^[a-z0-9.]{2,6}$/i.test(sourceExt)
          ? sourceExt
          : ".bin";
      const outBuf = await convertAudioBuffer(inBuf, targetFormat, cleanExt);
      res.setHeader(
        "Content-Type",
        targetFormat === "mp3" ? "audio/mpeg" : "audio/wav"
      );
      res.setHeader("Cache-Control", "no-store");
      res.send(outBuf);
    } catch (error) {
      res.status(500).json({
        error:
          error instanceof Error
            ? error.message
            : "FFmpeg audio conversion failed.",
      });
    }
  });

  app.post("/v1/audio/speech", async (req, res) => {
    if (!hasGeminiKey()) {
      res.status(503).json({ error: "Speech preview key is not configured on this server." });
      return;
    }
    const { input, response_format } = req.body ?? {};
    if (typeof input !== "string" || !input.trim()) {
      res.status(400).json({ error: "'input' text is required." });
      return;
    }
    try {
      const wavBuffer = await synthesizeGeminiAudio({ text: input });
      if (response_format === "mp3") {
        const mp3Buffer = await convertAudioBuffer(wavBuffer, "mp3", ".wav");
        res.setHeader("Content-Type", "audio/mpeg");
        res.send(mp3Buffer);
        return;
      }
      res.setHeader("Content-Type", "audio/wav");
      res.send(wavBuffer);
    } catch (error) {
      const { status, message } = formatUpstreamError(error, "Speech generation failed.");
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/stt/transcribe", async (req, res) => {
    if (!hasGeminiKey()) {
      res.status(503).json({
        error: "Gemini transcription key is not configured on this server. Connect a local ApsaraVox server for offline Whisper/MMS.",
      });
      return;
    }

    const { audioBase64, mimeType, language, outputFormat } = req.body ?? {};
    if (typeof audioBase64 !== "string" || !audioBase64.trim()) {
      res.status(400).json({ error: "audioBase64 payload is required." });
      return;
    }

    const t0 = Date.now();
    try {
      const result = await transcribeWithGemini({
        audioBase64: audioBase64.trim(),
        mimeType: typeof mimeType === "string" ? mimeType : "audio/wav",
        language: typeof language === "string" ? language : "km",
        outputFormat: outputFormat === "srt" ? "srt" : "text",
      });
      res.json({
        text: result.text,
        engine: "gemini",
        model: result.model,
        language: language || "km",
        format: outputFormat === "srt" ? "srt" : "text",
        latencyMs: Date.now() - t0,
      });
    } catch (error) {
      const { status, message } = formatUpstreamError(
        error,
        "Failed to transcribe audio with Gemini."
      );
      res.status(status).json({ error: message });
    }
  });

  app.post(
    "/v1/audio/transcriptions",
    express.raw({ type: "multipart/form-data", limit: "25mb" }),
    async (req, res) => {
      if (!hasGeminiKey()) {
        res.status(503).json({
          error: "Cloud Gemini transcription key unavailable. Point OPENAI_BASE_URL to your local http://127.0.0.1:8765/v1 for offline Whisper/MMS.",
        });
        return;
      }

      try {
        const contentType = String(req.headers["content-type"] || "");
        let audioBase64 = "";
        let mimeType = "audio/wav";
        let language = "km";
        let responseFormat = "json";

        if (contentType.includes("multipart/form-data") && Buffer.isBuffer(req.body)) {
          const parsed = parseMultipartForm(req.body, contentType);
          if (!parsed.file || parsed.file.data.length === 0) {
            res.status(400).json({ error: "Multipart 'file' audio field is required." });
            return;
          }
          audioBase64 = parsed.file.data.toString("base64");
          mimeType = parsed.file.mimeType;
          language = parsed.fields.language || "km";
          responseFormat = parsed.fields.response_format || "json";
        } else if (req.body && typeof req.body === "object" && typeof req.body.audioBase64 === "string") {
          audioBase64 = req.body.audioBase64;
          mimeType = req.body.mimeType || "audio/wav";
          language = req.body.language || "km";
          responseFormat = req.body.response_format || "json";
        } else {
          res.status(400).json({ error: "Send multipart/form-data with 'file' or JSON with 'audioBase64'." });
          return;
        }

        const outFormat = responseFormat === "srt" ? "srt" : "text";
        const result = await transcribeWithGemini({
          audioBase64,
          mimeType,
          language,
          outputFormat: outFormat,
        });

        if (responseFormat === "text" || responseFormat === "srt") {
          res.setHeader("Content-Type", "text/plain; charset=utf-8");
          res.send(result.text);
          return;
        }
        res.json({
          text: result.text,
          engine: "gemini",
          model: result.model,
        });
      } catch (error) {
        const { status, message } = formatUpstreamError(error, "Transcription request failed.");
        res.status(status).json({ error: message });
      }
    }
  );

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`ApsaraVox Studio running on http://0.0.0.0:${PORT}`);
  });
}

createApp();
