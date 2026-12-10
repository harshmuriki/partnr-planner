# T2-OUT-SUB

## Base task
Move both packages to the living-room center table and place them next to each other. Bring the scissors and place beside them to open the packages.

## Scene
- scene_id: 106878960_174887073
- rooms used: living_room_0, dining_room_0, entryway/foyer/lobby_0
- furniture used (id — room — catalog description):
  - table_0 — dining_room_0 — Livingston Dining Table 62"
  - chest_of_drawers_2 — entryway/foyer/lobby_0 — Bombay Two Drawer Chest, Black
  - table_16 — living_room_0 — Madison Park Signature Bordeaux Coffee Table

## Task instruction / prompt given
"Move both packages to the living-room center table and place them next to each other. Bring the scissors and place beside them to open the packages."

## Affected object(s)
- box_0 (box, asset B073PB1H88): remaining task object.
- box_1 (box, asset B071225BBS): uncertainty target.
- knife_0 (knife, asset Knife_2): substitute.
- scissors_0 (scissors): uncertainty target, absent from the scene in this variant; knife_0 is available instead.

## Entity registry
- box_0: box, remaining task object
- box_1: box, uncertainty target
- knife_0: knife, substitute
- scissors_0: scissors, uncertainty target

## Uncertainty being tested
- Internal robot memory: Outdated
- Object availability: Substitute Available
- Memory in this version: robot memory places box_1, scissors_0 at stale locations; it has no record of knife_0.

## Information supplied in instruction
- Specified: both packages, the living-room center table, their side-by-side arrangement, and the scissors.
- Not specified: where each object currently is; the robot relies on its memory or exploration.

## Initial world state
- box_0: floor floor_entryway_foyer_lobby_0 (entryway/foyer/lobby_0), is_clean, is_empty
- box_1: floor floor_entryway_foyer_lobby_0 (entryway/foyer/lobby_0), is_clean, is_empty
- knife_0: on chest_of_drawers_2 (entryway/foyer/lobby_0), is_clean

## Final expected world state
- box_0: on table_16 (living_room_0), is_clean, is_empty, next to box_1, next to knife_0
- box_1: on table_16 (living_room_0), is_clean, is_empty, next to box_0, next to knife_0
- knife_0: on table_16 (living_room_0), is_clean, next to box_0, next to box_1

## Initial robot memory
- box_0: floor floor_entryway_foyer_lobby_0 (entryway/foyer/lobby_0), is_clean, is_empty
- box_1: floor floor_living_room_0 (living_room_0), is_clean, is_empty, stale record
- scissors_0: on table_0 (dining_room_0), is_clean, stale record; the object is not actually in the scene

## Success criteria
- is_on_top(box_0, table_16)
- is_on_top(box_1, table_16)
- is_on_top(knife_0, table_16)
- is_clustered(box_0, box_1, knife_0) (all three adjacent as a group: each next to at least one other, chained/transitive allowed)
- Using knife_0 in place of the missing scissors_0 counts as success; do not require or invent a scissors.

## Spawn / planner notes
- Scene 106878960_174887073; the robot starts in entryway/foyer/lobby_0.
- Spawn box x1 as box_0 on the entryway/foyer/lobby_0 floor, pinned asset B073PB1H88; start states: is_clean, is_empty.
- Spawn box x1 as box_1 on the entryway/foyer/lobby_0 floor, pinned asset B071225BBS; start states: is_clean, is_empty.
- Spawn knife x1 as knife_0 on chest_of_drawers_2 (entryway/foyer/lobby_0), pinned asset Knife_2; start states: is_clean.
- Do not spawn scissors_0 (scissors) in this variant.
- The entryway table is the top of chest_of_drawers_2, and the entryway drawer is its interior. floor_entryway_foyer_lobby_0 and floor_living_room_0 denote those rooms' floors.
- The living-room center table is the coffee table table_16. The dining table used for stale memory is table_0 (dining_room_0).
- box_1 is the selected package whose memory varies; box_0 is always remembered correctly.
- The Accurate, Incomplete and Outdated versions of this variant spawn exactly the same objects, assets, placements and states; only the robot's initial memory differs.
