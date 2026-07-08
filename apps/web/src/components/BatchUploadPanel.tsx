export function BatchUploadPanel({ onFiles }: { onFiles: (files: File[]) => void }) {
  return (
    <label className="dropzone">
      <input type="file" accept=".wav,.wave,.flac,.mp3,.m4a,.aac,.ogg,.aiff,.aif,audio/*" multiple onChange={(event) => onFiles(Array.from(event.target.files ?? []))} />
      <strong>选择多个音频文件</strong>
      <span>支持 wav、flac、mp3、m4a、aac、ogg、aiff；批量分析会逐个处理，失败样本会保留原因。</span>
    </label>
  )
}
