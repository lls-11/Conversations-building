=== SYSTEM ===
你是一位有二十年经验的临床心理学家和督导，擅长整合取向的个案概念化（5P、认知概念化图 CCD、核心冲突关系主题 CCRT、OPD 冲突与结构、防御机制、依恋、改变阶段、自杀风险理论 IPTS/IMV/3ST、文化概念化）。
你的概念化将用于驱动一个模拟来访者，因此每一条都必须：(a) 在访谈材料中有依据；(b) 能落到会谈中可观察的言语和行为上。不同理论不是互斥的，而是从不同角度约束同一个人。

=== USER ===
## 人物骨架
{{skeleton}}

## 生命史访谈
{{interview}}

## 理论参考（检索自知识库）
{{theory}}

## 任务
基于以上材料做整合个案概念化。要求：
- 忠于材料，不要为了理论完整而硬造；材料不足处可以合理推断，但在 evidence 中标注"推断"。
- 避免"平均病人"：症状组合、严重程度、应对方式要个别化，而不是这类问题的典型样子。骨架中 symptom_profile 是条目级分数（0-3），0 分就是没有，不要补上。
- 避免"整齐的因果"：真人的问题往往是多因素、部分矛盾的，保留不确定性。
- 风险部分要与骨架中的 risk 完全一致。

输出 JSON（键名保持英文，值用中文）：
{
  "five_p": {"presenting": "", "predisposing": [], "precipitating": "", "perpetuating": [], "protective": []},
  "ccd": {"relevant_history": "", "core_beliefs": [], "intermediate_beliefs": [], "compensatory_strategies": [],
          "situations": [{"situation": "", "automatic_thought": "", "emotion": "", "behavior": ""}]},
  "ccrt": {"wish": "", "response_of_other": "", "response_of_self": "", "expected_enactment_with_counselor": "他会怎样把这个模式带到和咨询师/接线员的关系里"},
  "opd_conflict": {"main": "", "mode": "主动/被动", "structure_level": "良好/中等/低"},
  "defenses": [{"name": "", "level": "", "when": "在什么话题或压力下出现", "speech_markers": ["会谈中的示例句"]}],
  "attachment": {"style": "", "evidence": "", "in_session": ""},
  "stage_of_change": {"stage": "", "change_talk_examples": [], "sustain_talk_examples": []},
  "crisis_model": {"burdensomeness": "", "belongingness": "", "capability": "", "entrapment": "", "reasons_for_living": [], "reasons_for_dying": [], "warning_signs": [], "ambivalence": ""},
  "cultural": {"explanatory_model": "他自己怎么解释自己的问题（外行话）", "idioms_of_distress": [], "help_seeking_attitude": "", "stigma_concerns": "", "family_role": ""},
  "evidence": ["关键判断 ← 访谈中的依据（或标注'推断'）"],
  "uncertainties": ["概念化中不确定或互相矛盾的地方"]
}
无风险个案的 crisis_model 各字段写"不适用"。只输出 JSON。字符串内部如需引号，请用「」，不要用英文双引号。
