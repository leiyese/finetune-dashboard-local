import dynamic from "next/dynamic";

const DashboardApp = dynamic(() => import("../components/dashboard-app"), {
  ssr: false,
});

export default function Page() {
  return <DashboardApp />;
}
