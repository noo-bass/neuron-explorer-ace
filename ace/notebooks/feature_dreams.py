# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "polars", "altair"]
# ///
"""Feature-visualization "dreams" for renderer layer 12 (#8): listen to audio made to switch one neuron on hard.

    uvx marimo edit --sandbox ace/notebooks/feature_dreams.py

Data: runs/feature_dreams/ (fetch with `modal volume get --force ace-neuron-runs feature_dreams runs/`),
made by ace/feature_dreams.py.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    return Path, alt, json, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Dreams for renderer neurons

    **What a dream is.** The images in Goodfire's essay are made by running a model backwards. Start from noise,
    then nudge the picture again and again in whatever way makes one neuron fire harder. What's left is the pattern
    that neuron responds to, with nothing else attached. Here the "picture" is a 10-second song in the renderer's
    compressed form (250 frames × 64 numbers). The neuron is in layer 12 of ACE's renderer. One saved plan (the
    lo-fi piano song from the layer-12 pilot) is held fixed throughout, so the caption and the planner's audio
    codes never change. Only the sound is nudged.

    **The tricks that stop it making static.** At every one of 500 steps, the song is shifted in time by up to 10
    frames and made slightly louder or quieter, so only patterns that survive being moved can win. It is also
    penalised for leaving the range a real song occupies, and for jumping from frame to frame more than 1.5× a
    real song does.

    **The settings you can compare.**
    - *Which neuron (or group).* N5455 (the one that removed piano when pushed), its negative side "N5455−", N2732,
      the pair 5455 + 2732 together, two neurons picked at random, and a **control** with no target at all.
    - *Which denoising step.* The renderer cleans up noise over 8 steps. **Early** (t = 0.9, mostly noise) is where
      the N5455 push removed the piano. **Mid** (t = 0.5) is halfway.
    - *Where it starts.* From **noise** (a pure dream), or from **the song** itself (DeepDream-style: amplify what
      the neuron already hears in it).

    **Readings** are in units of that neuron's own spread over the real song: 1 means "one normal swing", so
    20 means far beyond anything the real song does. Every clip is peak-normalised, so loudness differences are
    hidden; the original peak is in the table.
    """)
    return


@app.cell
def _(Path, json, mo):
    RUN = Path(mo.notebook_dir()).parents[1] / "runs" / "feature_dreams"
    results = json.load(open(RUN / "results.json"))
    return RUN, results


@app.cell
def _(pl, results):
    table = pl.DataFrame([{k: v for k, v in d.items() if k != "curve"} for d in results["dreams"]]).select(
        "unit", "timestep", "start", "reading_on_song", "reading_on_dream", "out_of_range", "rough_vs_song", "peak", "file"
    )
    return (table,)


@app.cell
def _(mo):
    mo.md("""
    ## How far each dream pushed its neuron

    `reading_on_song` is the neuron on the real song; `reading_on_dream` is the same neuron on the finished dream
    (both averaged over 8 noise draws, without jitter). `out_of_range` and `rough_vs_song` show how much the dream
    bent the two rules (0 and below 1.5 mean it kept to them). Middle-step dreams bend them more, and there the random
    neurons go as high as N5455, so a high reading on its own does not mean the neuron is special.
    """)
    return


@app.cell
def _(pl, table):
    table.with_columns(pl.col(pl.Float64).round(2)).sort("timestep", "start", "unit")
    return


@app.cell
def _(alt, pl, results):
    curves = pl.DataFrame([
        {"unit": d["unit"], "setting": f"{d['timestep']} / from {d['start']}", "step": i, "reading": v}
        for d in results["dreams"] if d["unit"] != "control" for i, v in enumerate(d["curve"]) if i % 5 == 0
    ])  # every 5th step keeps the chart under Altair's 5,000-row limit
    alt.Chart(curves).mark_line(strokeWidth=1.2).encode(
        x="step:Q", y=alt.Y("reading:Q", title="reading (spreads of the real song)"), color="unit:N",
        facet=alt.Facet("setting:N", columns=2),
    ).properties(width=300, height=180, title="Reading during optimisation (jittered, so it wobbles)")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Listen

    Pick a denoising step and a starting point. Each row is one neuron, with the no-target control at the top. The
    untouched song is first, for reference.
    """)
    return


@app.cell
def _(mo):
    step_pick = mo.ui.radio(options=["early", "mid"], value="early", label="denoising step")
    start_pick = mo.ui.radio(options=["noise", "song"], value="noise", label="start from")
    mo.hstack([step_pick, start_pick], justify="start", gap=3)
    return start_pick, step_pick


@app.cell
def _(RUN, mo, results, start_pick, step_pick):
    rows = [mo.hstack([mo.md("**untouched song**").style({"width": "220px"}), mo.audio((RUN / "untouched.wav").read_bytes())],
                      justify="start")]
    for d in results["dreams"]:
        if d["timestep"] == step_pick.value and d["start"] == start_pick.value:
            label = f"**{d['unit']}**<br>reading {d['reading_on_dream']:.1f} (song {d['reading_on_song']:.2f})"
            rows.append(mo.hstack([mo.md(label).style({"width": "220px"}), mo.audio((RUN / d["file"]).read_bytes())],
                                  justify="start"))
    mo.vstack(rows)
    return


if __name__ == "__main__":
    app.run()
