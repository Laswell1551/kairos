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

The versioned archival release has been created at
https://doi.org/10.5281/zenodo.21454737. Do not add the 1.2-GB primary-dataset
ZIP or the downloaded external GrapeSLAM files to this repository: the scripts
retrieve them from their original public records.

The archive DOI and public repository URL have been inserted in:

- `CITATION.cff`
- `../02_title_page_editor_only/TitlePage.tex`
- `../02_title_page_editor_only/DATA_AND_CODE_ACCESS_FOR_EDITOR.md`

Then recompile the title page and complete the Editorial Manager upload using
`../SUBMISSION_CHECKLIST.md`.
