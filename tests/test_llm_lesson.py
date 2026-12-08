# test_llm_lesson.py: Verifies proper LLM lessons are written and judged by the reasoning bank.
from agents.reasoning_bank import LLMLessonWriter

DEBRIEF = """Trip outcome: caught.
Route (8 moves): border15 (entry point) -> cam2 (camera) -> border4 (entry point) -> civ2 (village) -> peak2 (mountain)
Caught near: civ2 (village).
Conditions: mostly Rain; 2 of 8 moves at night.
Places known so far: entry point 21, village 6, mountain 9, camera 4, water 1.
Places where I have been caught before: civ2 x2, civ3 x1.
Current weights: {"avoid_villages": 0.3, "avoid_station_area": 0.2, "avoid_high_centrality": 0.2, "prefer_low_viewshed": 0.2, "avoid_capture_sites": 0.3, "avoid_threat_cells": 0.2}
Return updated weights for every concern and a one-sentence lesson."""
writer = LLMLessonWriter(effort=None)

for i in range(3):
    result = writer(DEBRIEF)
    print(f"\nCall {i + 1}:")
    print("result:", result)
    print("cumulative usage:", writer.usage())