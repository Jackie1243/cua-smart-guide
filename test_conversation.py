from ai_engine import get_ai_response

questions = [
    "hello",
    "tell me about prorgams and fees, how many semesters, and scholarships",
    "list all programs",
    "how many years does a master's take",
    "where is the campus located",
    "tell me about the AI program",
    "what are the courses in it",
    "how much is tuition",
    "how do i apply as an international student",
    "wat is cua",
]

history = []

for i, q in enumerate(questions, 1):
    print(f"\n{'='*70}")
    print(f"TURN {i}: {q}")
    print('='*70)

    answer = get_ai_response(q, chat_history=history)
    print(answer[:600])  # first 600 chars per turn
    if len(answer) > 600:
        print(f"\n... [{len(answer) - 600} more chars]")

    # Append to history so the next turn has context
    history.append({"role": "user", "content": q})
    history.append({"role": "assistant", "content": answer})