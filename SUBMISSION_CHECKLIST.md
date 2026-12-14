# Submission checklist

1. [x] Configure local Voyage, Groq, and Pinecone credentials in ignored `.env`.
2. [x] Document the Pinecone index, dimension, namespace, metadata, and upsert strategy.
3. [ ] Install dependencies, run `pytest`, and test an upload plus answerable and unanswerable questions against the live providers.
4. [ ] Run `python -m eval.run_eval` and add the measured output to `eval/results.md` and the README.
5. [ ] Publish this project as a public GitHub repository. Verify `.env` is absent from the repository.
6. [ ] Deploy the Docker app to Render or Hugging Face Spaces and set the provider credentials in the host dashboard.
7. [ ] Verify the live URL in a private browser window, including the console, citation rendering, and no-answer path.
8. [ ] Add the final live URL, public GitHub URL, and resume link to the README.
9. [ ] Submit the assessment form with the repo, live URL, and resume link.
