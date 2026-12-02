"""Explore HTTP request validation without starting a server."""

from pydantic import ValidationError

from src.api_models import QuestionRequest


def main() -> None:
    """Accept a valid request and reject invalid inputs"""
    request = QuestionRequest.model_validate_json(
        '{"question": "Which port does the server use?"}'
    )

    print("Validated request:")
    print(request.model_dump_json(indent=2))

    invalid_requests = [
        '{"question": "   "}',
        '{"question": "Which port?", "k": -1}',
        '{"question": "Which port?", "k": "3"}',
        '{"question": "Which port?", "method": "unknown"}',
    ]

    for payload in invalid_requests:
        print("\nInput:", payload)

        try:
            QuestionRequest.model_validate_json(payload)
        except ValidationError as error:
            print("Rejected:", error)


if __name__ == "__main__":
    main()
