"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Icon } from "@/components/Icon";
import { sendChatMessage, synthesizeSpeech, transcribeAudio } from "@/lib/api";
import type { Product } from "@/lib/types";

type Message = {
  role: "assistant" | "user";
  text: string;
  products?: Product[];
  evidence?: string[];
};

type RecognitionResult = { transcript: string };
type RecognitionLike = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((event: { results: ArrayLike<ArrayLike<RecognitionResult>> }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};
type RecognitionConstructor = new () => RecognitionLike;
type ListeningMode = "dictation" | "conversation";
type RecordingSession = {
  stream: MediaStream;
  context: AudioContext;
  source: MediaStreamAudioSourceNode;
  processor: ScriptProcessorNode;
  chunks: Float32Array[];
};

function encodeWav(chunks: Float32Array[], sourceRate: number): Blob {
  const sampleCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const samples = new Float32Array(sampleCount);
  let offset = 0;
  for (const chunk of chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }
  const targetRate = 16000;
  const targetCount = Math.floor(sampleCount * targetRate / sourceRate);
  const data = new ArrayBuffer(44 + targetCount * 2);
  const view = new DataView(data);
  const writeText = (position: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(position + index, value.charCodeAt(index));
    }
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + targetCount * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, targetCount * 2, true);
  for (let index = 0; index < targetCount; index += 1) {
    const sourceIndex = Math.min(sampleCount - 1, Math.floor(index * sourceRate / targetRate));
    const sample = Math.max(-1, Math.min(1, samples[sourceIndex] || 0));
    view.setInt16(44 + index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Blob([data], { type: "audio/wav" });
}

function getRecognitionConstructor(): RecognitionConstructor | undefined {
  const speechWindow = window as Window & {
    SpeechRecognition?: RecognitionConstructor;
    webkitSpeechRecognition?: RecognitionConstructor;
  };
  return speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition;
}

export function ChatWidget({
  onAdd,
  onOpenProduct,
  voiceAvailability,
}: {
  onAdd: (product: Product) => void;
  onOpenProduct: (product: Product) => void;
  voiceAvailability: { stt: boolean; tts: boolean };
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [conversationId, setConversationId] = useState(() =>
    typeof window === "undefined" ? "" : window.crypto.randomUUID());
  const [sending, setSending] = useState(false);
  const [voiceMode, setVoiceMode] = useState(false);
  const [listening, setListening] = useState(false);
  const [recording, setRecording] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [readingMessageIndex, setReadingMessageIndex] = useState<number | null>(null);
  const [voiceNotice, setVoiceNotice] = useState("");
  const [language, setLanguage] = useState("en-IN");
  const listRef = useRef<HTMLDivElement>(null);
  const recognitionRef = useRef<RecognitionLike | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const speechRequestRef = useRef(0);
  const recordingRef = useRef<RecordingSession | null>(null);
  const startTimerRef = useRef<number | null>(null);
  const voiceModeRef = useRef(false);
  const sendingRef = useRef(false);
  const startListeningRef = useRef<(mode: ListeningMode) => void>(() => {});
  const submitMessageRef = useRef<(text: string) => Promise<void>>(async () => {});

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, sending]);

  function finishSpeech(resumeListening: boolean, requestId: number) {
    if (requestId !== speechRequestRef.current) return;
    setSpeaking(false);
    setReadingMessageIndex(null);
    if (resumeListening && voiceModeRef.current) {
      startTimerRef.current = window.setTimeout(() => {
        startListeningRef.current("conversation");
      }, 350);
    }
  }

  function playBrowserSpeech(text: string, resumeListening: boolean, requestId: number) {
    if (!window.speechSynthesis) {
      setVoiceNotice("Speech playback is unavailable in this browser.");
      finishSpeech(resumeListening, requestId);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = language === "hi-en" ? "hi-IN" : language;
    utterance.onend = () => finishSpeech(resumeListening, requestId);
    utterance.onerror = (event) => {
      if (event.error !== "canceled" && event.error !== "interrupted") {
        setVoiceNotice("Browser speech playback failed. Check your device’s audio output and try again.");
      }
      finishSpeech(resumeListening, requestId);
    };
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }

  function stopReadAloud() {
    speechRequestRef.current += 1;
    const player = audioRef.current;
    if (player) {
      player.pause();
      if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
      audioRef.current = null;
    }
    window.speechSynthesis?.cancel();
    setSpeaking(false);
    setReadingMessageIndex(null);
  }

  async function readAloud(text: string, resumeListening = false, messageIndex?: number) {
    const requestId = speechRequestRef.current + 1;
    speechRequestRef.current = requestId;
    const previousPlayer = audioRef.current;
    if (previousPlayer) {
      previousPlayer.pause();
      if (previousPlayer.src.startsWith("blob:")) URL.revokeObjectURL(previousPlayer.src);
      audioRef.current = null;
    }
    window.speechSynthesis?.cancel();
    setVoiceNotice("");
    setSpeaking(true);
    setReadingMessageIndex(messageIndex ?? null);
    let browserFallbackStarted = false;
    const fallbackToBrowserSpeech = (notice: string) => {
      if (browserFallbackStarted || requestId !== speechRequestRef.current) return;
      browserFallbackStarted = true;
      const currentPlayer = audioRef.current;
      if (currentPlayer) {
        currentPlayer.pause();
        if (currentPlayer.src.startsWith("blob:")) URL.revokeObjectURL(currentPlayer.src);
        audioRef.current = null;
      }
      setVoiceNotice(notice);
      playBrowserSpeech(text, resumeListening, requestId);
    };
    if (voiceAvailability.tts) {
      try {
        const audio = await synthesizeSpeech(text, language);
        if (requestId !== speechRequestRef.current) return;
        if (resumeListening && !voiceModeRef.current) {
          finishSpeech(false, requestId);
          return;
        }
        if (!audio.size) throw new Error("Gnani returned an empty audio file.");
        const source = URL.createObjectURL(audio);
        const player = new Audio(source);
        audioRef.current = player;
        player.onended = () => {
          URL.revokeObjectURL(source);
          if (audioRef.current === player) audioRef.current = null;
          finishSpeech(resumeListening, requestId);
        };
        player.onerror = () => {
          fallbackToBrowserSpeech("Gnani audio could not be played. Trying your browser’s voice instead.");
        };
        await player.play();
        return;
      } catch (error) {
        if (requestId !== speechRequestRef.current) return;
        const detail = error instanceof Error ? error.message : "The speech request failed.";
        fallbackToBrowserSpeech(`${detail} Trying your browser’s voice instead.`);
        return;
      }
    } else {
      setVoiceNotice("Gnani text-to-speech isn’t configured; using your browser’s voice.");
    }
    playBrowserSpeech(text, resumeListening, requestId);
  }

  async function submitMessage(text: string) {
    const message = text.trim();
    if (!message || sendingRef.current || !conversationId) return;
    setVoiceNotice("");
    setMessages((items) => [...items, { role: "user", text: message }]);
    setDraft("");
    sendingRef.current = true;
    setSending(true);
    try {
      const reply = await sendChatMessage(conversationId, message);
      setMessages((items) => [...items, {
        role: "assistant",
        text: reply.text,
        products: reply.products,
        evidence: reply.evidence,
      }]);
      sendingRef.current = false;
      setSending(false);
      if (voiceModeRef.current) await readAloud(reply.text, true);
    } catch (error) {
      const text = error instanceof Error ? error.message : "I couldn’t connect just now. Please try again.";
      setMessages((items) => [...items, { role: "assistant", text }]);
      sendingRef.current = false;
      setSending(false);
      if (voiceModeRef.current) await readAloud(text, true);
    } finally {
      sendingRef.current = false;
      setSending(false);
    }
  }
  function startListening(mode: ListeningMode) {
    if (recognitionRef.current || sendingRef.current) return;
    const Recognition = getRecognitionConstructor();
    if (!Recognition) {
      setVoiceNotice("Voice input isn’t supported by this browser. You can continue by typing.");
      if (mode === "conversation") {
        voiceModeRef.current = false;
        setVoiceMode(false);
      }
      return;
    }
    const recognition = new Recognition();
    let receivedSpeech = false;
    recognition.lang = language === "hi-en" ? "hi-IN" : language;
    recognition.interimResults = false;
    recognition.continuous = false;
    recognition.onresult = (event) => {
      const spoken = event.results[0]?.[0]?.transcript?.trim();
      if (!spoken) return;
      receivedSpeech = true;
      if (mode === "conversation") {
        void submitMessageRef.current(spoken);
      } else {
        setDraft(spoken);
        setVoiceNotice("Review or edit the transcript, then send it.");
      }
    };
    recognition.onerror = () => {
      if (mode === "conversation" && voiceModeRef.current) {
        voiceModeRef.current = false;
        setVoiceMode(false);
      }
      setVoiceNotice("Microphone input stopped. Check microphone permission, then try again.");
    };
    recognition.onend = () => {
      setListening(false);
      recognitionRef.current = null;
      if (mode === "conversation" && voiceModeRef.current && !receivedSpeech) {
        startTimerRef.current = window.setTimeout(() => {
          startListeningRef.current("conversation");
        }, 500);
      }
    };
    recognitionRef.current = recognition;
    setVoiceNotice(mode === "conversation" ? "Listening. Speak when you’re ready." : "Listening…");
    setListening(true);
    try {
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setListening(false);
      setVoiceNotice("Couldn’t start the microphone. Check browser permission and try again.");
      if (mode === "conversation") {
        voiceModeRef.current = false;
        setVoiceMode(false);
      }
    }
  }

  useEffect(() => {
    submitMessageRef.current = submitMessage;
    startListeningRef.current = startListening;
  });

  function stopVoiceChat(showNotice = true) {
    speechRequestRef.current += 1;
    voiceModeRef.current = false;
    setVoiceMode(false);
    recognitionRef.current?.stop();
    recognitionRef.current = null;
    if (startTimerRef.current !== null) window.clearTimeout(startTimerRef.current);
    startTimerRef.current = null;
    const player = audioRef.current;
    if (player) {
      player.pause();
      if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
      audioRef.current = null;
    }
    window.speechSynthesis?.cancel();
    setListening(false);
    setSpeaking(false);
    setReadingMessageIndex(null);
    if (showNotice) setVoiceNotice("Voice chat ended.");
  }

  function toggleVoiceChat() {
    if (voiceModeRef.current) {
      stopVoiceChat();
      return;
    }
    if (!getRecognitionConstructor()) {
      setVoiceNotice("Live voice chat isn’t supported by this browser. Try a Chromium-based browser or use text chat.");
      return;
    }
    voiceModeRef.current = true;
    setVoiceMode(true);
    setVoiceNotice("");
    startListening("conversation");
  }

  function toggleDictation() {
    if (recording) {
      void stopGnaniRecording();
      return;
    }
    if (listening && !voiceMode) {
      recognitionRef.current?.stop();
      setVoiceNotice("Listening stopped.");
      return;
    }
    if (voiceAvailability.stt && typeof navigator.mediaDevices !== "undefined"
      && typeof window.AudioContext === "function") {
      void startGnaniRecording();
      return;
    }
    startListening("dictation");
  }

  async function startGnaniRecording() {
    setVoiceNotice("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const context = new AudioContext();
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1);
      const session: RecordingSession = { stream, context, source, processor, chunks: [] };
      processor.onaudioprocess = (event) => {
        session.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
        event.outputBuffer.getChannelData(0).fill(0);
      };
      source.connect(processor);
      processor.connect(context.destination);
      recordingRef.current = session;
      setRecording(true);
      setVoiceNotice("Recording. Stop to send this clip to Gnani for transcription.");
    } catch {
      setVoiceNotice("Couldn’t access the microphone. Check browser permission and try again.");
    }
  }

  async function stopGnaniRecording() {
    const session = recordingRef.current;
    if (!session) return;
    recordingRef.current = null;
    session.processor.disconnect();
    session.source.disconnect();
    session.stream.getTracks().forEach((track) => track.stop());
    await session.context.close();
    setRecording(false);
    if (!session.chunks.length) {
      setVoiceNotice("No audio was captured. Try recording again.");
      return;
    }
    setVoiceNotice("Transcribing your recording…");
    try {
      const sttLanguage = language === "hi-en" ? "en-IN" : language;
      const transcript = await transcribeAudio(
        encodeWav(session.chunks, session.context.sampleRate),
        sttLanguage,
      );
      setDraft(transcript);
      setVoiceNotice("Review or edit the transcript, then send it.");
    } catch (error) {
      setVoiceNotice(error instanceof Error ? error.message : "Gnani could not transcribe that recording.");
    }
  }

  function startNewChat() {
    stopVoiceChat(false);
    const recordingSession = recordingRef.current;
    if (recordingSession) {
      recordingRef.current = null;
      recordingSession.processor.disconnect();
      recordingSession.source.disconnect();
      recordingSession.stream.getTracks().forEach((track) => track.stop());
      void recordingSession.context.close();
      setRecording(false);
    }
    setMessages([]);
    setDraft("");
    setVoiceNotice("");
    setConversationId(window.crypto.randomUUID());
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitMessage(draft);
  }

  useEffect(() => () => {
    recognitionRef.current?.stop();
    recordingRef.current?.processor.disconnect();
    recordingRef.current?.source.disconnect();
    recordingRef.current?.stream.getTracks().forEach((track) => track.stop());
    void recordingRef.current?.context.close();
    audioRef.current?.pause();
    window.speechSynthesis?.cancel();
    if (audioRef.current?.src.startsWith("blob:")) URL.revokeObjectURL(audioRef.current.src);
    if (startTimerRef.current !== null) window.clearTimeout(startTimerRef.current);
  }, []);

  return (
    <section className="chat-panel page-chat" aria-label="ZentroMart shopping assistant">
      <div className="chat-messages page-chat-messages" ref={listRef} aria-live="polite">
        {messages.length === 0 && (
          <div className="chat-welcome">
            <div className="welcome-orb"><Icon name="spark" size={27} /></div>
            <h1>What are you looking for?</h1>
            <p>Name the product or product type you came for. I’ll show matching listings only—no unrelated recommendations or add-ons.</p>
          </div>
        )}
        {messages.map((message, index) => (
          <div className={`chat-message-row ${message.role}`} key={`${index}-${message.role}`}>
            {message.role === "assistant" && <div className="message-avatar"><Icon name="spark" size={13} /></div>}
            <div className="message-content">
              <div className={`message-bubble ${message.role}`}>{message.text}</div>
              {message.role === "assistant" && (
                <button className="read-aloud" type="button"
                  onClick={() => readingMessageIndex === index ? stopReadAloud() : void readAloud(message.text, false, index)}
                  aria-label={readingMessageIndex === index ? "Stop reading aloud" : "Read aloud"}
                  title={readingMessageIndex === index ? "Stop reading aloud" : "Read aloud"}>
                  <Icon name={readingMessageIndex === index ? "close" : "speaker"} size={14} />
                  {readingMessageIndex === index ? "Stop" : "Read aloud"}
                </button>
              )}
              {message.evidence && message.evidence.length > 0 && (
                <div className="message-sources">Sources: {message.evidence.join(" · ")}</div>
              )}
              {message.products && message.products.length > 0 && (
                <div className="chat-product-list" aria-label={`${message.products.length} matching catalog items`}>
                  {message.products.map((product) => (
                    <article className="chat-product" key={product.sku}>
                      <button className="chat-product-image" type="button" onClick={() => onOpenProduct(product)}
                        style={{ backgroundImage: `url("${product.image_url}")` }}
                        aria-label={`View ${product.title}`} />
                      <div className="chat-product-copy">
                        <small>{product.brand} · {product.category_label}</small>
                        <button className="chat-product-name" type="button" onClick={() => onOpenProduct(product)}>
                          {product.title}
                        </button>
                        <strong>₹{product.price.toLocaleString("en-IN")}</strong>
                        <span className="chat-product-rating">★ {product.rating.toFixed(1)} · {product.stock > 0 ? "In stock" : "Out of stock"}</span>
                      </div>
                      <button className="mini-add" type="button" disabled={!product.stock} onClick={() => onAdd(product)}
                        aria-label={`Add ${product.title} to cart`}>
                        <Icon name="plus" size={16} />
                      </button>
                    </article>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}
        {sending && (
          <div className="chat-message-row assistant">
            <div className="message-avatar"><Icon name="spark" size={13} /></div>
            <div className="message-bubble assistant typing"><span /><span /><span /></div>
          </div>
        )}
      </div>

      <div className="chat-compose-area">
        {voiceNotice && <div className="voice-notice" role="status">{voiceNotice}</div>}
        {voiceMode && (
          <div className="voice-mode-status" role="status">
            <span className={`voice-pulse${listening ? " active" : ""}`} />
            {speaking ? "Zentro is speaking" : listening ? "Listening for your next request" : sending ? "Preparing your reply" : "Voice chat is on"}
          </div>
        )}
        <form className="chat-composer page-chat-composer" onSubmit={onSubmit}>
          <button
            type="button"
            className={`composer-icon${(listening || recording) && !voiceMode ? " listening" : ""}`}
            onClick={toggleDictation}
            disabled={voiceMode || sending}
            aria-label={listening && !voiceMode || recording ? "Stop dictation" : "Dictate a message"}
            title={listening && !voiceMode || recording ? "Stop dictation" : "Dictate a message"}
          >
            <Icon name="mic" size={20} />
          </button>
          <input
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            placeholder="Describe the product you came for…"
            aria-label="Message Zentro"
            maxLength={1500}
            disabled={sending || recording}
          />
          <button className="send-button" type="submit" disabled={!draft.trim() || sending || recording} aria-label="Send message">
            <Icon name="send" size={17} />
          </button>
        </form>
        <div className="composer-tools">
          <button className={`voice-call-button${voiceMode ? " active" : ""}`} type="button" onClick={toggleVoiceChat}
            disabled={recording || sending && !voiceMode}
            aria-pressed={voiceMode} aria-label={voiceMode ? "End voice chat" : "Start voice chat"}
            title={voiceMode ? "End voice chat" : "Start voice chat"}>
            <Icon name={voiceMode ? "close" : "mic"} size={16} />
            <span>{voiceMode ? "End voice chat" : "Voice chat"}</span>
          </button>
          {voiceMode && (
            <label className="voice-language-control">
              <span className="sr-only">Voice language</span>
              <select value={language} onChange={(event) => setLanguage(event.target.value)} aria-label="Voice language">
                <option value="en-IN">English</option>
                <option value="hi-IN">Hindi</option>
                <option value="hi-en">Hinglish</option>
              </select>
            </label>
          )}
          <button className="new-chat-button" type="button" onClick={startNewChat}
            aria-label="Start a new chat" title="Start a new chat">
            <Icon name="plus" size={16} /><span>New chat</span>
          </button>
          <span className="chat-disclaimer">Product and support questions, all in one chat.</span>
        </div>
      </div>
    </section>
  );
}
