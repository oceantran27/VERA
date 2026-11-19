import React, { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";

import Home from "../app/page";
import EvidencePanel from "../app/components/EvidencePanel";
import PresentationPanel from "../app/components/PresentationPanel";
import ReportView, { Selection } from "../app/components/ReportView";
import type { ResearchReport } from "../app/lib/types";
import report from "./fixtures/report_vera_q.json";

const saved = report as unknown as ResearchReport;

function Reader() {
  const [selected, setSelected] = useState<Selection | null>(null);
  return (
    <>
      <ReportView report={saved} selected={selected} onSelect={setSelected} />
      <EvidencePanel report={saved} selected={selected} />
    </>
  );
}

describe("Home", () => {
  it("renders the workflow shell", () => {
    render(<Home />);
    expect(screen.getByText("VERA")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /start research/i })).toBeInTheDocument();
    expect(screen.getAllByText(/trace back/i).length).toBeGreaterThan(0);
  });
});

describe("the report of a saved run", () => {
  it("shows the outline sections and a button for every citation", () => {
    render(<Reader />);
    for (const section of saved.outline!.sections) {
      expect(screen.getAllByText(section.name).length).toBeGreaterThan(0);
    }
    expect(screen.getAllByRole("button", { name: /show the evidence of r\d+/i }).length).toBeGreaterThan(0);
  });

  it("opens the original abstract sentences behind a citation", () => {
    render(<Reader />);
    expect(screen.getByText(/click a citation/i)).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: /show the evidence of r\d+/i })[0]);
    expect(screen.getByText(/original abstract sentences used/i)).toBeInTheDocument();
  });

  it("shows the presentation layer of the query-frame arm", () => {
    render(<PresentationPanel presentation={saved.presentation} />);
    expect(screen.getByText("How the question was read")).toBeInTheDocument();
    expect(screen.getByText(/Quick answer/)).toBeInTheDocument();
    expect(screen.getByText(/Connected statements/)).toBeInTheDocument();
  });
});
