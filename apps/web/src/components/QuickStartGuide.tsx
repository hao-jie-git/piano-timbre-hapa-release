export function QuickStartGuide() {
  return (
    <div className="quick-guide">
      {['上传音频', '选择模型', '查看报告'].map((item, index) => (
        <div key={item}>
          <span>{index + 1}</span>
          <strong>{item}</strong>
        </div>
      ))}
    </div>
  )
}
