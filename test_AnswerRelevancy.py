from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model = GeminiModel("gemini-2.0-flash-lite"),
    include_reason=True,

)
test_case = LLMTestCase(
    input="What if these shoes don't fit?",
    actual_output="We offer a 30-day full refund at no extra cost."
)

evaluate(test_cases=[test_case], metrics=[metric])