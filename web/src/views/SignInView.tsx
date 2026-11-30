import { useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import Container from "@cloudscape-design/components/container";
import Form from "@cloudscape-design/components/form";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import SpaceBetween from "@cloudscape-design/components/space-between";
import { useAuth } from "../auth/AuthContext";

// Gates the whole app: rendered whenever there is no session. Sign in with the username an administrator created. Accounts are created by an administrator
// (self sign-up is disabled); the first sign-in asks for a permanent password.
export default function SignInView() {
  const { signIn, completeNewPassword, pendingNewPassword, loading, error } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [local, setLocal] = useState<string | null>(null);

  return (
    <Box padding={{ top: "xxxl" }}>
      <div style={{ maxWidth: 440, margin: "0 auto" }}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            setLocal(null);
            if (!pendingNewPassword) void signIn(email.trim(), password);
            else if (newPassword !== confirm) setLocal("The passwords do not match.");
            else void completeNewPassword(newPassword);
          }}
        >
          <Form
            actions={
              <Button variant="primary" formAction="submit" loading={loading}>
                {pendingNewPassword ? "Set password and continue" : "Sign in"}
              </Button>
            }
          >
            <Container header={<Header variant="h1" description="Robot simulation on AWS">robots-sim</Header>}>
              <SpaceBetween size="m">
                {!pendingNewPassword ? (
                  <>
                    <FormField label="Username">
                      <Input autoComplete="username" value={email} onChange={({ detail }) => setEmail(detail.value)} />
                    </FormField>
                    <FormField label="Password">
                      <Input type="password" autoComplete="current-password" value={password}
                        onChange={({ detail }) => setPassword(detail.value)} />
                    </FormField>
                  </>
                ) : (
                  <>
                    <Alert type="info">This account needs a new permanent password before you continue.</Alert>
                    <FormField label="New password" constraintText="At least 12 characters with upper and lower case letters, digits and a symbol.">
                      <Input type="password" autoComplete="new-password" value={newPassword}
                        onChange={({ detail }) => setNewPassword(detail.value)} />
                    </FormField>
                    <FormField label="Confirm new password">
                      <Input type="password" autoComplete="new-password" value={confirm} onChange={({ detail }) => setConfirm(detail.value)} />
                    </FormField>
                  </>
                )}
                {(local || error) && <Alert type="error">{local ?? error}</Alert>}
              </SpaceBetween>
            </Container>
          </Form>
        </form>
      </div>
    </Box>
  );
}
