# זרימת עבודה — צוות + Claude

ה-repo הוא מקור האמת. כל אדם וכל Claude קוראים: `CLAUDE.md`, `docs/ROADMAP.md`, `docs/RUNS.md`.

## לפני שמריצים
1. `git pull`
2. ב-`docs/RUNS.md` בחר שורה פנויה (todo), שים את שמך ב-owner ושנה ל-running.
3. commit+push את העדכון הזה מיד — כדי שהשותף יראה שתפסת.

## הרצה (ECE-HPC)
בתוך `~/memflow` (clone של ה-repo): `git pull`, ואז:
`sbatch -J mf_<id> -o logs/<id>_%j.out run_one.sbatch <n> <seed> <max_steps> <ckpt_every> <n_eval> <lr>`
מעקב: `bash status.sh`. מייל בסיום.

## אחרי שהריצה הסתיימה
1. `git pull`
2. commit של `runs/<run>/results.json`, `summary.json` ו-`logs/<id>_*.out`
3. עדכן את השורה ב-RUNS.md: status=done, מלא tau_gen/tau_mem.
4. `git push`

## חלוקת עבודה
חלקו לפי שורות ב-RUNS.md (למשל: אחד n קטנים, השני n גדולים; או חלוקת ההתערבויות). אל תיגעו בשורה של owner אחר.

## לחבר Claude של שותף
הפנה את ה-Claude Code שלו ל-clone של ה-repo (`claude` בתוך התיקייה). `CLAUDE.md` נטען אוטומטית ונותן לו את כל ההקשר — מיושר מיד.
