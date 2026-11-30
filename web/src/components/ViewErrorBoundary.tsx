// A view that throws while rendering shows the error in place of the view; the navigation stays usable. Keyed by the
// route in App, so going to another page clears it.
import { Component, type ErrorInfo, type ReactNode } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";

export default class ViewErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("view failed to render", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <Alert type="error" header="This page failed to render">
        <Box variant="code">{this.state.error.message}</Box>
        <Box margin={{ top: "s" }}>Reload the page, or open another page from the navigation. The browser console has
          the details.</Box>
      </Alert>
    );
  }
}
