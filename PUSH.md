# How to publish this repository

1. Create a new **private** repository on GitHub named exactly:

   `carvision-role-3-baseline-model`

   Do not tick "Add a README" and do not add a .gitignore. Both are already here,
   and the .gitignore is what keeps the images and the checkpoints out of git.

2. Open a terminal in this folder.

3. Run these commands one by one:

```
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/carvision-role-3-baseline-model.git
git push -u origin main
```

4. Send the repository link to Hassan.

If git asks for credentials, use a personal access token as the password, not your
GitHub password.

Notes:

- The files contain Arabic text and are UTF-8. `.gitattributes` pins the line
  endings, so the CSVs will not show up as rewritten on a Windows machine.
- `git status` should show no `.pth` file and no image. If it does, the
  .gitignore was not copied — stop and check before pushing.
