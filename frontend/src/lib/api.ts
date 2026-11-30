import type { ChatReply, Product } from "@/lib/types";

const DEFAULT_API_BASE = process.env.NODE_ENV === "production"
  ? "https://zentromart-api.onrender.com"
  : "http://localhost:8000";
const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE).replace(/\/$/, "");

export async function getCatalog(signal?: AbortSignal): Promise<{ products: Product[]; categories: string[] }> {
  const response = await fetch(`${API_BASE}/api/products`, { signal });
  if (!response.ok) {
    throw new Error("The storefront API is unavailable.");
  }
  return response.json();
}

export async function sendChatMessage(conversationId: string, message: string): Promise<ChatReply> {
  const response = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId, message }),
  });
  if (!response.ok) {
    throw new Error("The shopping assistant could not connect. Please try again.");
  }
  return response.json();
}

export type VoiceAvailability = { stt: boolean; tts: boolean };

export async function getVoiceAvailability(): Promise<VoiceAvailability> {
  try {
    const response = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
    if (!response.ok) return { stt: false, tts: false };
    const payload = (await response.json()) as {
      gnani_stt_enabled?: boolean;
      gnani_tts_enabled?: boolean;
      gnani_voice_enabled?: boolean;
    };
    return {
      stt: Boolean(payload.gnani_stt_enabled),
      tts: Boolean(payload.gnani_tts_enabled ?? payload.gnani_voice_enabled),
    };
  } catch {
    return { stt: false, tts: false };
  }
}

export async function synthesizeSpeech(text: string, language = "auto"): Promise<Blob> {
  const response = await fetch(`${API_BASE}/api/voice/synthesize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language }),
  });
  if (!response.ok) {
    let detail = "";
    try {
      const payload = (await response.json()) as { detail?: string };
      detail = payload.detail || "";
    } catch {
      detail = "";
    }
    throw new Error(detail || `Gnani speech request failed (HTTP ${response.status}).`);
  }
  const audio = await response.blob();
  if (!audio.size) throw new Error("Gnani returned an empty audio file.");
  return audio;
}

export async function transcribeAudio(audio: Blob, language = "en-IN"): Promise<string> {
  const body = new FormData();
  body.append("audio", audio, "voice-message.webm");
  const response = await fetch(
    `${API_BASE}/api/voice/transcribe?language=${encodeURIComponent(language)}`,
    {
    method: "POST",
    body,
    },
  );
  if (!response.ok) {
    throw new Error("Gnani could not transcribe that recording.");
  }
  const payload = (await response.json()) as { transcript: string };
  return payload.transcript;
}

export { API_BASE };
