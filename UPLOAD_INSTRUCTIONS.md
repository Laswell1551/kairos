# Public-release steps

This directory is an initialized local Git repository with the release
candidate already staged. Review the staged content, then publish it under the
authors' account:

```powershell
git status
git commit -m "Release reproducibility package for EAAI submission"
git branch -M main
git remote add origin <YOUR_PUBLIC_REPOSITORY_URL>
git push -u origin main
```

Create a tagged release (for example `v1.0.0`), connect the public repository
to Zenodo or another archival service, and obtain its versioned DOI. Do not add
the 1.2-GB primary-dataset ZIP or the downloaded external GrapeSLAM files to
this repository: the scripts retrieve them from their original public records.

After the DOI/URL exists, replace the placeholders in:

- `CITATION.cff`
- `../02_title_page_editor_only/TitlePage.tex`
- `../02_title_page_editor_only/DATA_AND_CODE_ACCESS_FOR_EDITOR.md`

Then recompile the title page and complete the Editorial Manager upload using
`../SUBMISSION_CHECKLIST.md`.
