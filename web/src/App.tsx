import AppLayout from "@cloudscape-design/components/app-layout";
import SideNavigation from "@cloudscape-design/components/side-navigation";
import TopNavigation from "@cloudscape-design/components/top-navigation";
import { useAuth } from "./auth/AuthContext";
import ViewErrorBoundary from "./components/ViewErrorBoundary";
import { go, useRoute } from "./nav";
import CompareView from "./views/CompareView";
import ControlStacksView from "./views/ControlStacksView";
import DatasetsView from "./views/DatasetsView";
import DemosView from "./views/DemosView";
import SuitesView from "./views/SuitesView";
import SweepsView from "./views/SweepsView";
import ModelsView from "./views/ModelsView";
import RobotsView from "./views/RobotsView";
import ScenesView from "./views/ScenesView";
import SignInView from "./views/SignInView";
import SimulationView from "./views/SimulationView";
import TrainingView from "./views/TrainingView";

export default function App() {
  const { email, signOut } = useAuth();
  const route = useRoute();
  if (!email) return <SignInView />;
  return (
    <>
      <div id="top-nav" style={{ position: "sticky", top: 0, zIndex: 1002 }}>
        <TopNavigation
          identity={{ href: "#/scenes", title: "robots-sim" }}
          utilities={[
            {
              type: "menu-dropdown",
              text: email,
              iconName: "user-profile",
              items: [{ id: "signout", text: "Sign out" }],
              onItemClick: ({ detail }) => detail.id === "signout" && signOut(),
            },
          ]}
        />
      </div>
      <AppLayout
        headerSelector="#top-nav"
        toolsHide
        navigation={
          <SideNavigation
            header={{ href: "#/scenes", text: "Robot simulation" }}
            activeHref={`#/${route.section}`}
            onFollow={(e) => {
              e.preventDefault();
              go(e.detail.href);
            }}
            items={[
              // what you run and train on (packages, trained models, datasets), then what you do with them
              { type: "section-group", title: "Catalog", items: [
                { type: "link", text: "Scenes", href: "#/scenes" },
                { type: "link", text: "Robots", href: "#/robots" },
                { type: "link", text: "Control stacks", href: "#/stacks" },
                { type: "link", text: "Models", href: "#/models" },
                { type: "link", text: "Datasets", href: "#/datasets" },
              ] },
              { type: "section-group", title: "Workflows", items: [
                { type: "link", text: "Simulation", href: "#/simulation" },
                { type: "link", text: "Compare runs", href: "#/compare" },
                { type: "link", text: "Run suites", href: "#/suites" },
                { type: "link", text: "Training", href: "#/training" },
                { type: "link", text: "Training sweeps", href: "#/sweeps" },
              ] },
              { type: "section-group", title: "Demos", items: [
                { type: "link", text: "Watch it learn", href: "#/demos" },
              ] },
            ]}
          />
        }
        content={<ViewErrorBoundary key={`${route.section}/${route.itemId ?? ""}`}>{
          route.section === "robots" ? <RobotsView itemId={route.itemId} />
            : route.section === "stacks" ? <ControlStacksView itemId={route.itemId} />
            : route.section === "models" ? <ModelsView itemId={route.itemId} />
            : route.section === "simulation" ? <SimulationView route={route} />
            : route.section === "compare" ? <CompareView query={route.query} />
            : route.section === "demos" ? <DemosView />
            : route.section === "suites" ? <SuitesView itemId={route.itemId} />
            : route.section === "sweeps" ? <SweepsView sweepId={route.itemId} />
            : route.section === "datasets" ? <DatasetsView itemId={route.itemId} query={route.query} />
            : route.section === "training" ? <TrainingView itemId={route.itemId} query={route.query} /> : <ScenesView itemId={route.itemId} />
        }</ViewErrorBoundary>}
      />
    </>
  );
}
