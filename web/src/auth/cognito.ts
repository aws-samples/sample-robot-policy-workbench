// Minimal Cognito client: direct calls to the Cognito Identity Provider API (InitiateAuth / RespondToAuthChallenge),
// no SDK. Supports USER_PASSWORD_AUTH, the NEW_PASSWORD_REQUIRED first-login challenge of an admin-created user,
// and REFRESH_TOKEN_AUTH. The session lives in localStorage, as AWS Amplify's default does: it survives closing the tab and the
// browser, is shared by the tabs of the app, and is renewed with the refresh token until that expires (30 days).
import { getConfig } from "../config";

const SESSION_KEY = "robots-sim-session";

export interface StoredSession {
  idToken: string;
  accessToken: string;
  refreshToken?: string;
  expiresAt: number; // epoch ms
  email: string;
}

export class AuthError extends Error {
  constructor(message: string, public code?: string) {
    super(message);
    this.name = "AuthError";
  }
}

async function cognitoRequest<T>(target: string, body: Record<string, unknown>): Promise<T> {
  const { region } = getConfig();
  const res = await fetch(`https://cognito-idp.${region}.amazonaws.com/`, {
    method: "POST",
    headers: { "Content-Type": "application/x-amz-json-1.1", "X-Amz-Target": `AWSCognitoIdentityProviderService.${target}` },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new AuthError(data?.message || data?.__type || `Cognito error (${res.status})`, data?.__type);
  return data as T;
}

interface AuthResult {
  AuthenticationResult?: { IdToken: string; AccessToken: string; RefreshToken?: string; ExpiresIn: number };
  ChallengeName?: string;
  Session?: string;
}

export type SignInResult = { kind: "signedIn"; session: StoredSession } | { kind: "newPasswordRequired"; session: string };

export async function signIn(email: string, password: string): Promise<SignInResult> {
  const { userPoolClientId, region } = getConfig();
  if (!userPoolClientId || !region) throw new AuthError("Sign-in is not configured on this deployment.");
  const r = await cognitoRequest<AuthResult>("InitiateAuth", {
    AuthFlow: "USER_PASSWORD_AUTH",
    ClientId: userPoolClientId,
    AuthParameters: { USERNAME: email, PASSWORD: password },
  });
  if (r.ChallengeName === "NEW_PASSWORD_REQUIRED" && r.Session) return { kind: "newPasswordRequired", session: r.Session };
  if (!r.AuthenticationResult) throw new AuthError(r.ChallengeName ? `Unsupported challenge ${r.ChallengeName}` : "No tokens returned.");
  return { kind: "signedIn", session: store(r.AuthenticationResult, email) };
}

export async function completeNewPassword(email: string, newPassword: string, session: string): Promise<StoredSession> {
  const r = await cognitoRequest<AuthResult>("RespondToAuthChallenge", {
    ClientId: getConfig().userPoolClientId,
    ChallengeName: "NEW_PASSWORD_REQUIRED",
    Session: session,
    ChallengeResponses: { USERNAME: email, NEW_PASSWORD: newPassword },
  });
  if (!r.AuthenticationResult) throw new AuthError("Password change did not return tokens.");
  return store(r.AuthenticationResult, email);
}

export async function refresh(s: StoredSession): Promise<StoredSession | null> {
  if (!s.refreshToken) return null;
  try {
    const r = await cognitoRequest<AuthResult>("InitiateAuth", {
      AuthFlow: "REFRESH_TOKEN_AUTH",
      ClientId: getConfig().userPoolClientId,
      AuthParameters: { REFRESH_TOKEN: s.refreshToken },
    });
    if (!r.AuthenticationResult) return null;
    return store({ ...r.AuthenticationResult, RefreshToken: s.refreshToken }, s.email);
  } catch {
    return null;
  }
}

function store(a: NonNullable<AuthResult["AuthenticationResult"]>, email: string): StoredSession {
  const s: StoredSession = { idToken: a.IdToken, accessToken: a.AccessToken, refreshToken: a.RefreshToken,
    expiresAt: Date.now() + a.ExpiresIn * 1000, email };
  localStorage.setItem(SESSION_KEY, JSON.stringify(s));
  return s;
}

export function loadSession(): StoredSession | null {
  try {
    sessionStorage.removeItem(SESSION_KEY);                    // left by an earlier version of the app
    const raw = localStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as StoredSession;
    if (!s.idToken) return null;
    return s;
  } catch {
    return null;
  }
}

export function clearSession(): void {
  localStorage.removeItem(SESSION_KEY);
}

/** Call ``cb`` when another tab signs in, refreshes or signs out (the ``storage`` event); returns the unsubscribe function. */
export function onSessionChange(cb: (s: StoredSession | null) => void): () => void {
  const handler = (e: StorageEvent) => {
    if (e.key === SESSION_KEY || e.key === null) cb(loadSession());
  };
  window.addEventListener("storage", handler);
  return () => window.removeEventListener("storage", handler);
}
