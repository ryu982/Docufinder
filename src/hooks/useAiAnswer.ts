import { useState, useCallback, useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { AiAnalysis } from "../types/search";
import { IS_LITE } from "../utils/buildFlavor";
import { getErrorMessage } from "../types/error";

interface AiTokenEvent {
  request_id: string;
  token: string;
}

interface AiCompleteEvent extends AiAnalysis {
  request_id: string;
}

interface AiErrorEvent {
  request_id: string;
  error: string;
}

export interface UseAiAnswerReturn {
  answer: string;
  isStreaming: boolean;
  analysis: AiAnalysis | null;
  error: string | null;
  askedQuery: string;
  ask: (query: string, folderScope?: string | null) => void;
  reset: () => void;
}

const ERROR_COOLDOWN_MS = 2000;
const DUPLICATE_GUARD_TTL_MS = 5 * 60 * 1000;

function normalizeKey(query: string, folderScope?: string | null): string {
  return `${query.trim().replace(/\s+/g, " ").toLowerCase()}::${folderScope ?? ""}`;
}

export function useAiAnswer(): UseAiAnswerReturn {
  const [answer, setAnswer] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [analysis, setAnalysis] = useState<AiAnalysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [askedQuery, setAskedQuery] = useState("");
  const unlistenRefs = useRef<UnlistenFn[]>([]);
  const requestIdRef = useRef("");
  const inFlightRef = useRef(false);
  const lastSuccessRef = useRef<{ key: string; at: number } | null>(null);
  const lastErrorAtRef = useRef(0);
  const pendingTokensRef = useRef("");
  const rafIdRef = useRef<number | null>(null);

  const flushPendingTokens = useCallback(() => {
    rafIdRef.current = null;
    const chunk = pendingTokensRef.current;
    if (!chunk) return;
    pendingTokensRef.current = "";
    setAnswer((prev) => prev + chunk);
  }, []);

  const clearTokenBuffer = useCallback(() => {
    pendingTokensRef.current = "";
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
  }, []);

  // Tauri event 리스너 등록 (StrictMode 중복 방지: cancelled flag)
  useEffect(() => {
    let cancelled = false;

    const setup = async () => {
      const u1 = await listen<AiTokenEvent>("ai-token", (e) => {
        if (cancelled) return;
        if (e.payload.request_id !== requestIdRef.current) return;
        pendingTokensRef.current += e.payload.token;
        if (rafIdRef.current === null) {
          rafIdRef.current = requestAnimationFrame(flushPendingTokens);
        }
      });
      const u2 = await listen<AiCompleteEvent>("ai-complete", (e) => {
        if (cancelled) return;
        if (e.payload.request_id !== requestIdRef.current) return;
        clearTokenBuffer();
        const { request_id: _, ...completed } = e.payload;
        const completedAnalysis = completed as AiAnalysis;
        // 백엔드 캐시 히트 시 ai-token 없이 ai-complete 만 도착하므로 최종 답변을 직접 동기화
        if (completedAnalysis.answer) {
          setAnswer(completedAnalysis.answer);
        }
        setAnalysis(completedAnalysis);
        setIsStreaming(false);
        inFlightRef.current = false;
      });
      const u3 = await listen<AiErrorEvent>("ai-error", (e) => {
        if (cancelled) return;
        if (e.payload.request_id !== requestIdRef.current) return;
        clearTokenBuffer();
        lastSuccessRef.current = null;
        lastErrorAtRef.current = Date.now();
        setError(e.payload.error);
        setIsStreaming(false);
        inFlightRef.current = false;
      });

      // setup 완료 시점에 이미 unmount 됐으면 즉시 해제
      if (cancelled) {
        u1(); u2(); u3();
      } else {
        unlistenRefs.current = [u1, u2, u3];
      }
    };
    setup();
    return () => {
      cancelled = true;
      clearTokenBuffer();
      if (inFlightRef.current) {
        inFlightRef.current = false;
        invoke("cancel_ai").catch(() => {});
      }
      unlistenRefs.current.forEach((fn) => fn());
      unlistenRefs.current = [];
    };
  }, [flushPendingTokens, clearTokenBuffer]);

  const ask = useCallback((query: string, folderScope?: string | null) => {
    const trimmed = query.trim();
    if (!trimmed) return;

    // lite: ask_ai 가 항상 Err — UI 진입점은 이미 숨겼지만, 혹시 남은 경로로 들어와도
    // IPC 를 쏘지 않고 백엔드와 같은 문구를 그대로 보여준다.
    if (IS_LITE) {
      setAskedQuery(trimmed);
      setAnswer("");
      setAnalysis(null);
      setIsStreaming(false);
      setError("이 설치본(내부망 전용)에는 AI 기능이 포함되어 있지 않습니다");
      return;
    }

    // 동기 in-flight 가드 (연타 / key-repeat / React 상태 반영 전 중복 호출 차단)
    if (inFlightRef.current) return;

    const now = Date.now();
    // 에러 직후 빠른 재시도 폭주 방지 (2초 쿨다운)
    if (lastErrorAtRef.current > 0 && now - lastErrorAtRef.current < ERROR_COOLDOWN_MS) {
      return;
    }

    // 동일 질문·동일 범위가 이미 성공 응답되어 있으면 중복 호출 생략 (초기화 후 재질문 가능)
    const key = normalizeKey(trimmed, folderScope);
    if (
      lastSuccessRef.current &&
      lastSuccessRef.current.key === key &&
      now - lastSuccessRef.current.at < DUPLICATE_GUARD_TTL_MS
    ) {
      return;
    }

    const requestId = crypto.randomUUID();
    requestIdRef.current = requestId;
    inFlightRef.current = true;
    lastSuccessRef.current = { key, at: now };
    clearTokenBuffer();
    setAskedQuery(trimmed);
    setAnswer("");
    setAnalysis(null);
    setError(null);
    setIsStreaming(true);
    invoke("ask_ai", {
      query: trimmed,
      folderScope: folderScope ?? null,
      requestId,
    }).catch((e) => {
      if (requestIdRef.current !== requestId) return;
      lastSuccessRef.current = null;
      lastErrorAtRef.current = Date.now();
      inFlightRef.current = false;
      const msg = getErrorMessage(e);
      setError(msg);
      setIsStreaming(false);
    });
  }, [clearTokenBuffer]);

  const reset = useCallback(() => {
    const wasInFlight = inFlightRef.current;
    requestIdRef.current = "";
    inFlightRef.current = false;
    lastSuccessRef.current = null;
    lastErrorAtRef.current = 0;
    clearTokenBuffer();
    setAskedQuery("");
    setAnswer("");
    setAnalysis(null);
    setError(null);
    setIsStreaming(false);
    if (wasInFlight && !IS_LITE) {
      invoke("cancel_ai").catch(() => {});
    }
  }, [clearTokenBuffer]);

  return { answer, isStreaming, analysis, error, askedQuery, ask, reset };
}
