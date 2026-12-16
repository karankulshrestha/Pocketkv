# Reporting sensitive problems

Use GitHub's private vulnerability reporting option under **Security** if
enabled. If unavailable, open a minimal issue asking the maintainer for a
private reporting channel. Keep sensitive details out of the public issue.
Include affected versions, impact and a minimal reproduction privately.

Keep KV files, traces, profiler output and prompts local. A retained KV file
contains model-derived information. Use a private cache directory and a new
filename per process. A forced shutdown can leave temporary files behind.
Only use the overwrite option on disposable files. The native reader builds
locally from source, so review changes before compiling an unfamiliar fork.
