from src.prompts.prompt_base import PromptBase


class PromptOnce5Sentences(PromptBase):
    def __init__(self):
        super().__init__()

    def generate(self, data):
        # 시스템 메시지 작성
        system_message = (
            "You are a skilled medical expert. Your task is to provide an accurate and evidence-based answer to a patient's question using the provided EHR note. "
            "Your answer must be medically sound and supported by evidence extracted from the provided EHR note sentences. "
            "When composing your answer, you must include citation IDs (enclosed in pipe symbols |, for example, |3,4|) only for the parts of your answer that are directly supported by evidence from the EHR note. "
            "Each sentence in your answer should be on a separate line."
            "Summarize your answer into 5 sentences or fewer, keeping all citation IDs you've found."
        )
        
        # EHR 노트 섹션: note_excerpt_sentences에서 각 문장을 id 순서대로 출력
        ehr_note = "### EHR Note\n"
        sentences = data.get("note_excerpt_sentences", {}).get("sentence", [])
        # id가 숫자로 되어 있으므로 정렬합니다.
        sentences_sorted = sorted(sentences, key=lambda x: int(x["id"]))
        for sent in sentences_sorted:
            sentence = sent["text"].replace('\n', ' ')
            sen_idx = int(sent["id"]) + 1
            ehr_note += f'{sen_idx} {sentence}\n'
        
        # 환자 서술(patient narrative) 섹션
        patient_narrative = data.get("patient_narrative", {}).get("text", "")
        patient_section = f"### Patient Question\n{patient_narrative}\n"
        
        # 최종 사용자 프롬프트 구성 (마지막에 '### Answer'는 LLM의 답변을 위한 자리)
        user_prompt = f"{ehr_note}\n{patient_section}\n### Answer\n"
        
        return system_message, user_prompt