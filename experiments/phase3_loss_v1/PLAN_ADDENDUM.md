This is an addition to the plan I already gave you. Where the two differ, this message wins. Everything else in the plan stays the same.

First, check the version line in the plan. This addition is for versions 2.1 and 2.2. If yours is a different version, tell me and stop. If it is right, save this message exactly as it is to experiments/phase3_loss_v1/PLAN_ADDENDUM.md.

1. MEMORY
This laptop has 16 GB in total and about 6 GB free. Give each solver run 2 GiB (2,147,483,648 bytes), not 8 GiB. This is the only R5 setting that changes, and it is the same for all configurations. In 1,238 old runs the highest memory use was 45 MB, so this should not change any result.

How to do it:
- Do not edit anything in experiments/r2_r5_r8, and do not use protocol.load() for the timing.
- Check the hash of R5's original protocol.json, copy its values, change only worker_memory_bytes, and check that nothing else differs. Save it as results/phase3_loss_v1/r5_protocol_2gib.json.
- Make a protocol.Protocol object from it, with test_only false and the SHA-256 of the new file. Pass it to schedule.build, release.check, NativeWorker, Campaign, default_meter and Results. The authorizations must name the new hash.
- Do the same checks against the solver settings that protocol.load() does.
- Add a test that refuses any protocol that differs from R5 in anything but memory.
- Everywhere the plan asks for 8 GiB of worker memory, use 2 GiB. The minimum free memory is 2.5 GiB. Aim for 4 GB.
- Save the peak memory of every run. If a run ends with a memory limit or uses more than 1 GiB, say so at the top of the report.
- List this change in the limits section of the report.

2. THIS COMPUTER
- This is not the computer where the repository was made. Record its system, processor, cores, memory, free disk space and Python version.
- If Python 3.13 or a C++17 compiler is missing, install it from its official source. Do not assume any path from the plan.
- If an exact package version does not exist for this computer, use the nearest one allowed by requirements.txt and requirements-models.txt, and record it.
- All R5 tests, CTest suites, native checks and export checks must pass here before training.
- Never compare new run times with the old ones. They come from another computer.
- Keep the computer awake during the whole job. After the first 100 timed runs, estimate the total time and record it.

3. WORK ALREADY DONE
- Keep all finished and valid work. Do not repeat finished fits.
- If you stopped or marked something as blocked only because of memory, change that status and continue from there.
- If your code or tests already use 8 GiB, update them and run all the tests again.

4. APPROVAL
I am Jawad Kotaich, the project owner. I approve this memory change. I approve in advance the clean roster, the Stage 1 timing and the Stage 2 timing, under the conditions in section 8 of the plan and with the changes in this message. I also approve installing the tools listed in section 9.2 and in part 2 above. Save my first message and this one together as the approval record.

Now continue and finish all phases, 3A to 3F, without stopping or asking me. Do not skip anything. Finish with the full report
