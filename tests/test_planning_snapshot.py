import asyncio

import pytest
from lxml import etree

from mv_law.application.contracts import CleanStep1Plan, Step1WirePlan
from mv_law.application.contracts.planning.step1_runner import ApplicationStep1Planner
from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationSourceUnit,
    ApplicationWindow,
)
from mv_law.matcher_graph.application_provenance.planning_runner import (
    plan_window_paths,
)


@pytest.mark.parametrize(
    "kind, expected_copies", [("built-in", 1), ("custom", 3), ("subclass", 3)]
)
def test_only_read_only_planners_share_a_snapshot(
    kind, expected_copies, tmp_path, monkeypatch
):
    class Responses:
        async def run_structured_messages(self, **kwargs):
            return Step1WirePlan(ops=[], planning_issues=[])

    class MutatingPlanner:
        async def plan(self, source_text, document, **kwargs):
            root = document.xml_tree.getroot()
            assert root.get("unit") is None
            root.set("unit", kwargs["unit_id"])
            await asyncio.sleep(0)
            assert root.get("unit") == kwargs["unit_id"]
            return CleanStep1Plan(ops=[])

    class MutatingSubclass(MutatingPlanner, ApplicationStep1Planner):
        pass

    base = ConsolidatedLawDocument(
        xml_tree=etree.ElementTree(etree.XML("<dokumente/>"))
    )
    copy = ConsolidatedLawDocument.copy
    copies = []

    def count_copy(document):
        copies.append(document)
        return copy(document)

    monkeypatch.setattr(ConsolidatedLawDocument, "copy", count_copy)
    window = ApplicationWindow(
        law="test",
        from_date="2000-01-01",
        to_date="2000-01-02",
        diff_path="withheld",
        source_units=[
            ApplicationSourceUnit(unit_id=f"u{i}", rendered_graph_text="L1 Test")
            for i in range(3)
        ],
    )
    planners = {
        "built-in": ApplicationStep1Planner(runner=Responses()),
        "custom": MutatingPlanner(),
        "subclass": MutatingSubclass(runner=Responses()),
    }
    paths = asyncio.run(
        plan_window_paths(
            step1_planner=planners[kind],
            base_doc=base,
            window=window,
            output_dir=tmp_path,
            trace_file_path=tmp_path / "trace.jsonl",
            show_progress=False,
            plan_path_concurrency=3,
        )
    )
    assert len(paths) == 3
    assert all(path.clean_plan is not None for path in paths.values())
    assert len(copies) == expected_copies
    assert base.xml_tree.getroot().get("unit") is None
