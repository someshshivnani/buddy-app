# Debug Session: groq-rag-403
- **Status**: [OPEN]
- **Issue**: Groq synthesis fails for retrieved Confluence RAG context while small test prompts succeed.
- **Debug Server**: http://127.0.0.1:7777/event
- **Log File**: .dbg/trae-debug-log-groq-rag-403.ndjson

## Reproduction Steps
1. Open `Knowledge Navigator`
2. Ask `what is db buddy?`
3. Observe retrieval succeeds but AI synthesis fails and fallback excerpts are shown

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | Groq rejects the current RAG payload content/shape, not the API key itself | High | Low | Pending |
| B | An alternative Groq model will accept the same or slightly reduced retrieval context | High | Medium | Pending |
| C | The backend is masking the true Groq error body, making it look like a generic 403 | High | Low | Pending |
| D | Console-level instrumentation around Groq request/response will reveal the exact blocking condition | High | Low | Pending |

## Log Evidence
- Pending instrumentation

## Verification Conclusion
- Pending
