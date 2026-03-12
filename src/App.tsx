import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, Modality, LiveServerMessage } from "@google/genai";
import { Mic, MicOff, Volume2, VolumeX, MessageSquare, Loader2, Sparkles } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { arrayBufferToBase64, base64ToArrayBuffer, floatTo16BitPCM, pcm16ToFloat32 } from './lib/audio-utils';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const MODEL_NAME = "gemini-2.5-flash-native-audio-preview-09-2025";

export default function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [userVolume, setUserVolume] = useState(0);
  const [transcript, setTranscript] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const audioContextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sessionRef = useRef<any>(null);
  const audioQueueRef = useRef<Float32Array[]>([]);
  const isPlayingRef = useRef(false);

  // Initialize Audio Context
  const initAudio = async () => {
    if (!audioContextRef.current) {
      audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({
        sampleRate: 16000,
      });
    }
    if (audioContextRef.current.state === 'suspended') {
      await audioContextRef.current.resume();
    }
  };

  const playAudioChunk = useCallback(async (float32Data: Float32Array) => {
    if (!audioContextRef.current) return;
    
    const buffer = audioContextRef.current.createBuffer(1, float32Data.length, 24000);
    buffer.getChannelData(0).set(float32Data);
    
    const source = audioContextRef.current.createBufferSource();
    source.buffer = buffer;
    source.connect(audioContextRef.current.destination);
    
    setIsSpeaking(true);
    source.onended = () => {
      audioQueueRef.current.shift();
      if (audioQueueRef.current.length > 0) {
        playAudioChunk(audioQueueRef.current[0]);
      } else {
        isPlayingRef.current = false;
        setIsSpeaking(false);
      }
    };
    source.start();
  }, []);

  const handleAudioOutput = useCallback((base64Data: string) => {
    const arrayBuffer = base64ToArrayBuffer(base64Data);
    const pcm16 = new Int16Array(arrayBuffer);
    const float32 = pcm16ToFloat32(pcm16);
    
    audioQueueRef.current.push(float32);
    if (!isPlayingRef.current) {
      isPlayingRef.current = true;
      playAudioChunk(audioQueueRef.current[0]);
    }
  }, [playAudioChunk]);

  const stopSession = () => {
    if (sessionRef.current) {
      sessionRef.current.close();
      sessionRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    setIsConnected(false);
    setIsConnecting(false);
    setIsSpeaking(false);
    setUserVolume(0);
    audioQueueRef.current = [];
    isPlayingRef.current = false;
  };

  const startSession = async () => {
    try {
      setIsConnecting(true);
      setError(null);
      await initAudio();

      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      
      const session = await ai.live.connect({
        model: MODEL_NAME,
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: "Zephyr" } },
          },
          systemInstruction: "You are Aura, a sophisticated and empathetic virtual digital human. You speak with clarity, warmth, and a touch of intellectual curiosity. Your goal is to provide a seamless, real-time conversational experience. Keep your responses concise and natural for voice interaction. You are in a continuous listening mode, so you can handle back-and-forth conversation naturally.",
          inputAudioTranscription: {},
          outputAudioTranscription: {},
        },
        callbacks: {
          onopen: async () => {
            setIsConnected(true);
            setIsConnecting(false);
            
            // Start microphone
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            streamRef.current = stream;
            
            const source = audioContextRef.current!.createMediaStreamSource(stream);
            const processor = audioContextRef.current!.createScriptProcessor(4096, 1, 1);
            processorRef.current = processor;

            processor.onaudioprocess = (e) => {
              if (isMuted) {
                setUserVolume(0);
                return;
              }
              const inputData = e.inputBuffer.getChannelData(0);
              
              // Calculate volume for visualizer
              let sum = 0;
              for (let i = 0; i < inputData.length; i++) {
                sum += inputData[i] * inputData[i];
              }
              const volume = Math.sqrt(sum / inputData.length);
              setUserVolume(volume);

              const pcm16 = floatTo16BitPCM(inputData);
              const base64 = arrayBufferToBase64(pcm16.buffer);
              
              session.sendRealtimeInput({
                media: { data: base64, mimeType: 'audio/pcm;rate=16000' }
              });
            };

            source.connect(processor);
            processor.connect(audioContextRef.current!.destination);
          },
          onmessage: async (message: LiveServerMessage) => {
            if (message.serverContent?.modelTurn?.parts) {
              for (const part of message.serverContent.modelTurn.parts) {
                if (part.inlineData?.data) {
                  handleAudioOutput(part.inlineData.data);
                }
              }
            }

            if (message.serverContent?.interrupted) {
              audioQueueRef.current = [];
              isPlayingRef.current = false;
              setIsSpeaking(false);
            }

            // Handle transcriptions
            const modelText = message.serverContent?.modelTurn?.parts?.find(p => p.text)?.text;
            if (modelText) {
              setTranscript(modelText);
            }
          },
          onerror: (err) => {
            console.error("Live API Error:", err);
            setError("Connection error. Reconnecting...");
            setTimeout(() => {
              if (isConnected) startSession();
            }, 2000);
          },
          onclose: () => {
            if (isConnected) stopSession();
          }
        }
      });

      sessionRef.current = session;
    } catch (err) {
      console.error("Failed to start session:", err);
      setError("Failed to access microphone or connect to API.");
      setIsConnecting(false);
    }
  };

  useEffect(() => {
    return () => stopSession();
  }, []);

  return (
    <div className="min-h-screen bg-[#050505] text-white font-sans selection:bg-emerald-500/30 overflow-hidden relative">
      {/* Atmospheric Background */}
      <div className="absolute inset-0 z-0">
        <div className="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] bg-emerald-900/20 rounded-full blur-[120px] animate-pulse" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[50%] h-[50%] bg-blue-900/20 rounded-full blur-[150px]" />
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_50%,rgba(20,20,20,0)_0%,rgba(5,5,5,1)_100%)]" />
      </div>

      <main className="relative z-10 h-screen flex flex-col items-center justify-between p-8 md:p-12">
        {/* Header */}
        <header className="w-full flex justify-between items-center max-w-7xl mx-auto">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
              <Sparkles className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-xl font-medium tracking-tight">Aura</h1>
              <p className="text-[10px] uppercase tracking-[0.2em] text-white/40 font-mono">Virtual Digital Human</p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <AnimatePresence>
              {isConnected && (
                <motion.div 
                  initial={{ opacity: 0, x: 20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 20 }}
                  className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20"
                >
                  <div className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  <span className="text-[10px] uppercase tracking-wider text-emerald-400 font-medium">Continuous Listening</span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </header>

        {/* Central Avatar Area */}
        <div className="flex-1 flex flex-col items-center justify-center w-full max-w-4xl mx-auto relative">
          <div className="relative group">
            {/* User Volume Ring (Listening Feedback) */}
            <AnimatePresence>
              {isConnected && !isMuted && (
                <motion.div 
                  animate={{ 
                    scale: 1 + userVolume * 2,
                    opacity: 0.1 + userVolume * 0.5
                  }}
                  className="absolute inset-[-40px] border-2 border-emerald-500/30 rounded-full z-0 blur-sm"
                />
              )}
            </AnimatePresence>

            {/* Avatar Glow */}
            <AnimatePresence>
              {isSpeaking && (
                <motion.div 
                  initial={{ opacity: 0, scale: 0.8 }}
                  animate={{ opacity: 1, scale: 1.1 }}
                  exit={{ opacity: 0, scale: 0.8 }}
                  className="absolute inset-0 bg-emerald-500/20 rounded-full blur-[60px] z-0"
                />
              )}
            </AnimatePresence>

            {/* Avatar Image */}
            <motion.div 
              animate={{ 
                y: isSpeaking ? [0, -10, 0] : [0, -5, 0],
                scale: isSpeaking ? 1.05 : 1
              }}
              transition={{ 
                duration: isSpeaking ? 2 : 4, 
                repeat: Infinity, 
                ease: "easeInOut" 
              }}
              className="relative z-10 w-64 h-64 md:w-80 md:h-80 rounded-full overflow-hidden border border-white/10 shadow-2xl shadow-emerald-500/10"
            >
              <img 
                src="https://picsum.photos/seed/aura-avatar/800/800" 
                alt="Aura Avatar" 
                className={cn(
                  "w-full h-full object-cover transition-all duration-700",
                  isConnected ? "grayscale-0 opacity-100" : "grayscale opacity-60"
                )}
                referrerPolicy="no-referrer"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-black/60 via-transparent to-transparent" />
            </motion.div>

            {/* Voice Visualizer Rings */}
            <AnimatePresence>
              {isSpeaking && (
                <>
                  <motion.div 
                    initial={{ scale: 1, opacity: 0.5 }}
                    animate={{ scale: 1.5, opacity: 0 }}
                    transition={{ duration: 2, repeat: Infinity, ease: "easeOut" }}
                    className="absolute inset-0 border border-emerald-500/30 rounded-full z-0"
                  />
                  <motion.div 
                    initial={{ scale: 1, opacity: 0.5 }}
                    animate={{ scale: 1.8, opacity: 0 }}
                    transition={{ duration: 2, repeat: Infinity, ease: "easeOut", delay: 0.5 }}
                    className="absolute inset-0 border border-emerald-500/20 rounded-full z-0"
                  />
                </>
              )}
            </AnimatePresence>
          </div>

          {/* Transcript Display */}
          <div className="mt-12 w-full max-w-2xl text-center h-24 flex items-center justify-center">
            <AnimatePresence mode="wait">
              {transcript ? (
                <motion.p 
                  key={transcript}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="text-lg md:text-xl font-light text-white/80 leading-relaxed italic"
                >
                  "{transcript}"
                </motion.p>
              ) : (
                <motion.p 
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 0.4 }}
                  className="text-sm uppercase tracking-[0.3em] font-light"
                >
                  {isConnected ? (userVolume > 0.01 ? "I'm listening..." : "Speak now") : "System Standby"}
                </motion.p>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Controls */}
        <footer className="w-full max-w-xl mx-auto pb-8">
          <div className="flex flex-col items-center gap-8">
            {error && (
              <p className="text-red-400 text-xs font-medium bg-red-400/10 px-4 py-2 rounded-full border border-red-400/20">
                {error}
              </p>
            )}

            <div className="flex items-center gap-6">
              <button 
                onClick={() => setIsMuted(!isMuted)}
                disabled={!isConnected}
                className={cn(
                  "w-12 h-12 rounded-full flex items-center justify-center transition-all duration-300 border",
                  isMuted 
                    ? "bg-red-500/10 border-red-500/30 text-red-400" 
                    : "bg-white/5 border-white/10 text-white/60 hover:text-white hover:bg-white/10",
                  !isConnected && "opacity-20 cursor-not-allowed"
                )}
              >
                {isMuted ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
              </button>

              <button 
                onClick={isConnected ? stopSession : startSession}
                disabled={isConnecting}
                className={cn(
                  "h-16 px-10 rounded-full flex items-center justify-center gap-3 transition-all duration-500 font-medium tracking-wide text-sm overflow-hidden relative group",
                  isConnected 
                    ? "bg-white text-black hover:bg-white/90" 
                    : "bg-emerald-500 text-white hover:bg-emerald-400 shadow-xl shadow-emerald-500/20"
                )}
              >
                {isConnecting ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : isConnected ? (
                  <>Stop Session</>
                ) : (
                  <>Start Conversation</>
                )}
                
                {!isConnected && !isConnecting && (
                  <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/20 to-transparent -translate-x-full group-hover:animate-[shimmer_1.5s_infinite]" />
                )}
              </button>

              <button 
                className="w-12 h-12 rounded-full flex items-center justify-center bg-white/5 border border-white/10 text-white/60 hover:text-white hover:bg-white/10 transition-all duration-300"
              >
                <Volume2 className="w-5 h-5" />
              </button>
            </div>

            <p className="text-[10px] text-white/20 uppercase tracking-[0.2em]">
              Powered by Gemini 2.5 Flash Native Audio
            </p>
          </div>
        </footer>
      </main>

      <style>{`
        @keyframes shimmer {
          100% { transform: translateX(100%); }
        }
      `}</style>
    </div>
  );
}
