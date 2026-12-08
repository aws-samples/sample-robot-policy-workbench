import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { setTokenProvider } from "../api/client";
import { clearSession, completeNewPassword, loadSession, onSessionChange, refresh, signIn as cognitoSignIn, type StoredSession } from "./cognito";

export interface AuthContextValue {
  email: string | null;
  loading: boolean;
  error: string | null;
  pendingNewPassword: boolean;
  signIn: (email: string, password: string) => Promise<void>;
  completeNewPassword: (newPassword: string) => Promise<void>;
  signOut: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<StoredSession | null>(() => loadSession());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<{ email: string; session: string } | null>(null);

  const signOut = useCallback(() => {
    clearSession();
    setSession(null);
    setPending(null);
  }, []);

  // The API client asks for a token before every call; refresh it a minute before it expires. The provider reads
  // the session from a ref updated during render and is installed during the first render: an effect would run
  // after the children's effects, so their first API calls right after sign-in would go out without a token.
  const sessionRef = useRef(session);
  sessionRef.current = session;
  useState(() => {
    setTokenProvider(async () => {
      const current = sessionRef.current;
      if (!current) return null;
      if (current.expiresAt - Date.now() < 60_000) {
        const next = await refresh(current);
        if (!next) {
          clearSession();
          sessionRef.current = null;
          setSession(null);
          return null;
        }
        sessionRef.current = next;
        setSession(next);
        return next.idToken;
      }
      return current.idToken;
    });
    return true;
  });

  // another tab signed in, signed out or refreshed the tokens: follow it (a refresh token that rotated there must not be reused here)
  useEffect(() => onSessionChange((s) => { sessionRef.current = s; setSession(s); }), []);

  const signIn = useCallback(async (email: string, password: string) => {
    setLoading(true);
    setError(null);
    try {
      const r = await cognitoSignIn(email, password);
      if (r.kind === "newPasswordRequired") setPending({ email, session: r.session });
      else setSession(r.session);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sign-in failed.");
    } finally {
      setLoading(false);
    }
  }, []);

  const finishNewPassword = useCallback(
    async (newPassword: string) => {
      if (!pending) return;
      setLoading(true);
      setError(null);
      try {
        setSession(await completeNewPassword(pending.email, newPassword, pending.session));
        setPending(null);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not set the new password.");
      } finally {
        setLoading(false);
      }
    },
    [pending],
  );

  const value = useMemo<AuthContextValue>(
    () => ({ email: session?.email ?? null, loading, error, pendingNewPassword: !!pending, signIn,
      completeNewPassword: finishNewPassword, signOut }),
    [session, loading, error, pending, signIn, finishNewPassword, signOut],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within AuthProvider");
  return ctx;
}
