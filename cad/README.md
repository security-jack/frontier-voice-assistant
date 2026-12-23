# Jabra Pi Enclosure — Final

The Universal True Saucer houses a Jabra Speak 410 and a pinless Raspberry Pi Zero 2 W. The four parts are `FrontBezel`, `SaucerCup`, `RearChassis`, and `WallBackplate`. The assembled enclosure is **Ø132.4 × 62.0 mm**, with a **Ø106.0 mm** flat back, a concealed 15° bayonet with flat dwell and detent, and a 16.0 mm Pi bay. It lies flat on a cabinet or mounts flush on a wall. Budget **~108.8 g PETG** and **~315 g assembled** per unit; print mass depends on the slicer settings.

## Print order

Send only these four files from `stl_final/`:

- `FrontBezel.stl` — Matte Light Grey / Warm Sand PETG
- `SaucerCup.stl` — Matte Black / Dark Charcoal PETG
- `RearChassis.stl` — Matte Black / Dark Charcoal PETG
- `WallBackplate.stl` — Matte Black / Dark Charcoal PETG

Copy-paste quotation text is right inside [`stl_final/PRINTER_SPEC_EMAIL.txt`](stl_final/PRINTER_SPEC_EMAIL.txt). Do not attach anything from `archive/`.

**PETG · 0.4 mm nozzle · fixed 0.20 mm layers, including the first layer · 4–5 perimeters · 15–20% gyroid infill · supports OFF.** Use the supplied orientations at 100% scale in mm. Check the slicer preview at the bayonet dwell and the nut-pocket bridges before starting a batch.

To regenerate, run `build_all(output_directory)` from `build_enclosure_final.py` in FreeCAD 1.1. Send the STLs only after `geometry-audit-final.json` reports `all_clear: true` and `export_status: "published"`.

## Hardware per unit

- 1 Jabra Speak 410 with its USB-A lead
- 1 pinless Raspberry Pi Zero 2 W (no GPIO header)
- 1 short, flexible micro-USB OTG pigtail (micro-USB male to USB-A female); 1 micro-USB Pi power lead and supply
- 12 uncut **M2 × 8 mm nylon screws**, 12 **4.0 mm AF × 3.0 mm nylon nuts**, and 12 **1.0 mm-thick nylon washers** (four sets each for the Pi, cup, and backplate)
- For wall mounting only: two suitable keyhole screws and anchors, or Command Strips rated for the assembled load and wall surface

## Assembly

1. With the rear bay open, slide the eight cup and rear nuts into their side-entry pockets. Drop the four Pi nuts into the deck from the speaker side.
2. Mount the Pi on its rear bosses with four screws and washers. Start the nylon screws by hand; tighten only until snug.
3. Bolt `SaucerCup` onto `RearChassis` with four screws and washers from the open front. Pass the Jabra USB-A plug down through `SaucerCup`'s center opening and through `RearChassis`'s deck slot into the rear bay, tucking the Jabra cord cleanly into the `213°` relief notch. Mate the USB-A plug to the flexible OTG socket, plug the OTG pigtail into the Pi's micro-USB data port, and route the power lead through the bottom exit groove.
4. Fit `WallBackplate` with the remaining four screw/washer sets, checking that no wire is pinched.
5. Lower the Jabra onto the deck with its foot flat. Align and insert the bezel tabs, hold the bezel about **0.30 mm** above the seam, twist **15°** to the stop, then let it settle into the detent. Lift slightly before turning it back to unlock.
6. Test USB audio and power. Set the enclosure flat on its backplate with the cord free, or hang it using the keyholes or Command Strips per the mounting hardware instructions.
