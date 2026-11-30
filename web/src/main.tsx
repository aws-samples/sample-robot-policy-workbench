import "@cloudscape-design/global-styles/index.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import Alert from "@cloudscape-design/components/alert";
import App from "./App";
import { AuthProvider } from "./auth/AuthContext";
import { loadConfig } from "./config";

const root = createRoot(document.getElementById("root")!);
loadConfig()
  .then(() =>
    root.render(
      <StrictMode>
        <AuthProvider>
          <App />
        </AuthProvider>
      </StrictMode>,
    ),
  )
  .catch((e) => root.render(<Alert type="error" header="Configuration missing">{String(e)}</Alert>));
