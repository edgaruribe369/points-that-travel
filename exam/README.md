# Marks and programs of the two exams

The two files with marks are word for word as they were written before the results were opened. All times are from December 22, 2026.

| marks | written | first output |
|---|---|---|
| [MARKS_BOARDS.md](MARKS_BOARDS.md) | 16:33:06 | 16:33:18 (exam board), 16:33:49 (fourteen other boards) |
| [MARKS_RERUNS.md](MARKS_RERUNS.md) | 16:43:58 | 16:44:00 (four lists) |

What a careful reader should know:

- **These are the times of our own computer.** Nobody else has witnessed them.
- **For the four lists, one command wrote the marks and then started the program.** That's why the output is only two seconds younger.
- **The time 16:46 inside `MARKS_RERUNS.md` is wrong.** It was guessed while the text was written. We left it as it was.
- **One program was repaired after its marks were fixed.** The loader for the fourteen other boards stopped at entries marked "NA" before it had printed a result. Now it skips them, and one column of its output has a new name. Its fingerprint was `ac8ad117ff15c58c`, and now it is `9ac2803a0bbe9a28`. This program isn't here, because it lists harnesses and models by name, and we name none of them in our results.

## Programs

The marks name the fingerprints of the programs. Here are the programs, unchanged:

| file in `programs/` | SHA-256 | marks |
|---|---|---|
| `who.py` | `7ff7043a63bd965c392813b767a1fe899b7c25224948fca80b513781513536c5` | boards |
| `exam_fh.py` | `c56772d0b66f35f0198f4a39f947135a059d13fba9621f8f30748787d3eb88e8` | boards |
| `boards.py` | `a3498c08249edcdef4d201ed65fe4fbde32487303f98e1426a368a843546f09b` | boards |
| `exam.py` | `be1f988571c13bd0248ee729eb17cb945e0ae9bb8ab157df4f1caacc334b47fe` | reruns |
| `fetch.py` | `a1200eb45fe64bc4fcd2eeb2a80e401c3fe02798018a81811e8cc4430182761b` | reruns |
| `twins.py` | `947e5fcfa65c9f5909bbe4f89803b9008381b94751f349356c749c207faa9c76` | reruns |

To check: `shasum -a 256 programs/*.py`. They need the downloaded source tables, which aren't here, so they are evidence and not a tool. For your own table use `points.py`.
