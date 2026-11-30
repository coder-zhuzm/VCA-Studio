import {
  Alert,
  Button,
  Card,
  Col,
  Collapse,
  Empty,
  Input,
  Popconfirm,
  Progress,
  Row,
  Segmented,
  Select,
  Slider,
  Space,
  Steps,
  Switch,
  Tag,
  Typography,
  Upload,
  message,
} from 'antd'
import { useEffect, useRef, useState } from 'react'
import {
  type AppSettingsInfo,
  type DaoziWarning,
  type JobRecord,
  type LyricSongCandidate,
  type ModelRecord,
  type PitchAdvice,
  type ProjectRecord,
  type VocalScore,
  getAudioStreamUrl,
  getPhraseOrigAudioUrl,
  getProjectAudioUrl,
  subscribeJobs,
  v2Api,
} from '../api/v2'
import { PitchRollCanvas } from '../components/PitchRollCanvas'
import { RangeAudioPlayer } from '../components/RangeAudioPlayer'

export function Workbench() {
  const [projects, setProjects] = useState<ProjectRecord[]>([])
  const [models, setModels] = useState<ModelRecord[]>([])
  const [projectId, setProjectId] = useState<string>('')
  const [project, setProject] = useState<ProjectRecord | null>(null)
  const [newProjName, setNewProjName] = useState('')
  const [selectedModelId, setSelectedModelId] = useState<string>('')

  const [step, setStep] = useState<number>(0)
  const [inputMode, setInputMode] = useState<'stems' | 'song'>('stems')
  const [score, setScore] = useState<VocalScore | null>(null)
  const [selectedPhraseId, setSelectedPhraseId] = useState<string | null>(null)
  const [lyricDrafts, setLyricDrafts] = useState<Record<string, string>>({})
  const [rawLyricsHint, setRawLyricsHint] = useState('')
  const [settingsInfo, setSettingsInfo] = useState<AppSettingsInfo | null>(null)
  const [yaohudKeyInput, setYaohudKeyInput] = useState('')
  const [showKeyConfig, setShowKeyConfig] = useState(false)
  const [songQuery, setSongQuery] = useState('')
  const [songCandidates, setSongCandidates] = useState<LyricSongCandidate[]>([])
  const [searchingLyrics, setSearchingLyrics] = useState(false)
  const [fetchingMid, setFetchingMid] = useState<string>('')
  const [daoziWarnings, setDaoziWarnings] = useState<DaoziWarning[]>([])
  const [pitchAdvice, setPitchAdvice] = useState<PitchAdvice | null>(null)

  // Direct RVC params
  const [directPitch, setDirectPitch] = useState<number>(0)
  const [indexRate, setIndexRate] = useState<number>(0.7)
  const [protect, setProtect] = useState<number>(0.33)
  const [rmsMixRate, setRmsMixRate] = useState<number>(0.8)

  // Red Line #8: Scale Lock MUST default to ON
  const [scaleLock, setScaleLock] = useState(true)
  const [loudnessPreset, setLoudnessPreset] = useState<'hot' | 'streaming'>('streaming')
  const [harmonyMode, setHarmonyMode] = useState<'auto' | 'keep' | 'mute'>('auto')
  const [vocalGainDb, setVocalGainDb] = useState<number>(0)
  const [instGainDb, setInstGainDb] = useState<number>(0)
  const [reverbWet, setReverbWet] = useState<number>(0.18)
  const [instTranspose, setInstTranspose] = useState<number>(0)
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null)
  const [audioVersion, setAudioVersion] = useState(1)
  const loadedProjectIdRef = useRef<string>('')
  const phraseRefs = useRef<Record<string, HTMLDivElement | null>>({})
  const selectedPhraseIdRef = useRef<string | null>(null)
  const pitchSaveTimerRef = useRef<number | null>(null)
  selectedPhraseIdRef.current = selectedPhraseId

  const loadList = async () => {
    const [pRes, mRes, sRes] = await Promise.all([
      v2Api.listProjects(),
      v2Api.listModels(),
      v2Api.getSettings().catch(() => null),
    ])
    setProjects(pRes.projects)
    setModels(mRes.models)
    if (sRes) setSettingsInfo(sRes.settings)
    if (!projectId && pRes.projects.length > 0) {
      setProjectId(pRes.projects[0].id)
    }
    if (!selectedModelId && mRes.models.length > 0) {
      const def = mRes.models.find((m) => m.is_default) ?? mRes.models[0]
      setSelectedModelId(def.id)
    }
  }

  const loadProject = async (pid: string) => {
    if (!pid) return
    const isSameProject = loadedProjectIdRef.current === pid
    loadedProjectIdRef.current = pid
    const res = await v2Api.getProject(pid)
    setProject(res.project)
    const sc = res.project.score as VocalScore
    const savedMixInst = Number((res.project.mix_params as Record<string, unknown> | undefined)?.transpose_inst_semitones ?? 0)
    if (sc && Array.isArray(sc.phrases)) {
      setScore(sc)
      setDirectPitch(sc.transpose_vocal_semitones ?? 0)
      setInstTranspose(sc.transpose_inst_semitones ?? savedMixInst)
      setLyricDrafts((prev) => {
        const drafts: Record<string, string> = {}
        for (const phr of sc.phrases) {
          const serverText = phr.new_lyrics || phr.orig_lyrics
          drafts[phr.id] = isSameProject && prev[phr.id] !== undefined ? prev[phr.id] : serverText
        }
        return drafts
      })
      setSelectedPhraseId((prev) => {
        if (isSameProject && prev && sc.phrases.some((p) => p.id === prev)) {
          return prev
        }
        return sc.phrases[0]?.id ?? null
      })
    } else {
      setScore(null)
      setSelectedPhraseId(null)
      setInstTranspose(savedMixInst)
    }
  }

  useEffect(() => {
    void loadList()
    const unsub = subscribeJobs((job) => {
      setActiveJob(job)
      if (job.status === 'succeeded' || job.status === 'failed') {
        setAudioVersion((v) => v + 1)
        if (job.project_id && (!loadedProjectIdRef.current || loadedProjectIdRef.current === job.project_id)) {
          void loadProject(job.project_id).then(() => {
            if (job.status === 'succeeded' && job.job_type === 'svs_render') {
              const curId = selectedPhraseIdRef.current
              if (curId) {
                requestAnimationFrame(() => {
                  phraseRefs.current[curId]?.scrollIntoView({ block: 'nearest' })
                })
              }
            }
          })
        }
        if (job.status === 'succeeded') {
          if (job.job_type === 'separate') setStep(1)
          else if (job.job_type === 'transcribe_score') setStep(2)
          else if (job.job_type === 'rvc_infer') setStep(3)
        }
      }
    })
    return unsub
  }, [])

  useEffect(() => {
    if (projectId) void loadProject(projectId)
  }, [projectId])

  const hasSource = Boolean(project?.source_audio_path)
  const hasStems = Boolean(project?.stems?.lead_dry || project?.stems?.instrumental)
  const hasScore = Boolean(score && score.phrases && score.phrases.length > 0)
  const hasVocal = Boolean(project?.stems?.rendered_lead_vocal || project?.stems?.ace_guide_vocal)
  const hasMaster = Boolean(project?.output_path)

  const handleCreateProject = async () => {
    const name = newProjName.trim() || `翻唱工程_${new Date().toLocaleTimeString('zh-CN', { hour12: false })}`
    const res = await v2Api.createProject(name, selectedModelId || undefined)
    setNewProjName('')
    await loadList()
    setSelectedPhraseId(null)
    setProjectId(res.project.id)
    setStep(0)
    message.success(`已创建工程：${res.project.name}`)
  }

  const handleDeleteProject = async () => {
    if (!project) return
    await v2Api.deleteProject(project.id)
    setProject(null)
    setProjectId('')
    setScore(null)
    await loadList()
    message.success('工程已删除')
  }

  const handleSmartPitch = async () => {
    if (!project) return
    try {
      const res = await v2Api.getPitchAdvice(project.id, selectedModelId || undefined)
      setPitchAdvice(res.advice)
      setDirectPitch(res.advice.transpose_vocal_semitones)
      setInstTranspose(res.advice.transpose_inst_semitones)
      if (score) {
        const next: VocalScore = {
          ...score,
          transpose_vocal_semitones: res.advice.transpose_vocal_semitones,
          transpose_inst_semitones: res.advice.transpose_inst_semitones,
        }
        setScore(next)
        await v2Api.saveScore(project.id, next)
      }
      message.success(res.advice.reason)
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleTransposeChange = async (field: 'transpose_vocal_semitones' | 'transpose_inst_semitones', val: number) => {
    if (field === 'transpose_vocal_semitones') setDirectPitch(val)
    if (field === 'transpose_inst_semitones') setInstTranspose(val)
    if (!project || !score) return
    const next: VocalScore = { ...score, [field]: val }
    setScore(next)
    await v2Api.saveScore(project.id, next)
  }

  const handleDirectRvc = async () => {
    if (!project) return
    try {
      const res = await v2Api.directRvcConvert(project.id, {
        model_id: selectedModelId || undefined,
        f0_up_key: directPitch,
        index_rate: indexRate,
        protect,
        rms_mix_rate: rmsMixRate,
      })
      setActiveJob(res.job)
      message.info('已启动 RVC v2 (48k + FAISS) 直接换声')
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleReflow = async (phraseId: string) => {
    if (!project) return
    try {
      const res = await v2Api.reflowPhrase(project.id, phraseId, lyricDrafts[phraseId] ?? '')
      setScore(res.score)
      setDaoziWarnings(res.warnings)
      message.success('已自动重新排音（支持任意增减字）')
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleNotePitchChange = (phraseId: string, noteId: string, newMidi: number) => {
    if (!score) return
    const next: VocalScore = {
      ...score,
      phrases: score.phrases.map((p) =>
        p.id !== phraseId
          ? p
          : {
              ...p,
              dirty: true,
              pitch_modified: true,
              notes: p.notes.map((n) => (n.id === noteId ? { ...n, midi: newMidi } : n)),
            },
      ),
    }
    setScore(next)
    if (project) {
      if (pitchSaveTimerRef.current !== null) {
        window.clearTimeout(pitchSaveTimerRef.current)
      }
      const pid = project.id
      pitchSaveTimerRef.current = window.setTimeout(() => {
        void v2Api.saveScore(pid, next).catch(() => {})
      }, 600)
    }
  }

  const handleRenderPhrase = async (phraseIds?: string[]) => {
    if (!project) return
    let latestScore = score
    // Auto-reflow if user edited lyric box directly without clicking "自动排音" first
    if (phraseIds && phraseIds.length === 1 && latestScore) {
      const pid = phraseIds[0]
      const targetPhr = latestScore.phrases.find((p) => p.id === pid)
      const draft = (lyricDrafts[pid] ?? '').trim()
      if (targetPhr && draft && draft !== (targetPhr.new_lyrics || targetPhr.orig_lyrics)) {
        try {
          const refRes = await v2Api.reflowPhrase(project.id, pid, draft)
          latestScore = refRes.score
          setScore(refRes.score)
          setDaoziWarnings(refRes.warnings)
        } catch (err) {
          message.error(String(err))
          return
        }
      }
    }
    if (latestScore) await v2Api.saveScore(project.id, latestScore)
    const res = await v2Api.renderPhrases(project.id, phraseIds, selectedModelId || undefined)
    setActiveJob(res.job)
    message.info(phraseIds ? '正在渲染该句改词试听（中文咬字 + RVC 48k）...' : '正在渲染全曲改词人声...')
  }

  const handleDeletePhrase = async (phraseId: string) => {
    if (!project || !score) return
    const remaining = score.phrases
      .filter((p) => p.id !== phraseId)
      .map((p, idx) => ({ ...p, index: idx }))
    const next: VocalScore = { ...score, phrases: remaining }
    setScore(next)
    if (selectedPhraseId === phraseId) {
      setSelectedPhraseId(remaining[0]?.id ?? null)
    }
    await v2Api.saveScore(project.id, next)
    message.success('已删除该句')
  }

  const activePhrase = score?.phrases.find((p) => p.id === selectedPhraseId) ?? null
  const activeModel = models.find((m) => m.id === selectedModelId) ?? null

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      {/* Top Compact Project & Model Bar */}
      <Card className="studio-panel" size="small" bodyStyle={{ padding: '12px 16px' }}>
        <Row gutter={[12, 10]} align="middle" justify="space-between">
          <Col flex="auto">
            <Space wrap size={10}>
              <Select
                style={{ width: 220 }}
                placeholder="选择当前翻唱工程"
                value={projectId || undefined}
                onChange={(pid) => {
                  setSelectedPhraseId(null)
                  setProjectId(pid)
                }}
                options={projects.map((p) => ({ value: p.id, label: p.name }))}
              />
              <Input
                placeholder="输入新工程名..."
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                onPressEnter={() => void handleCreateProject()}
                style={{ width: 170 }}
              />
              <Button type="primary" onClick={() => void handleCreateProject()}>
                新建工程
              </Button>
              {project && (
                <Popconfirm
                  title="永久删除当前工程及磁盘分轨文件？"
                  description="将同步物理清理该工程目录（分轨、缓存与成品母带），此操作不可撤销。"
                  okText="确认永久删除"
                  cancelText="取消"
                  okButtonProps={{ danger: true }}
                  onConfirm={() => void handleDeleteProject()}
                >
                  <Button danger type="text" size="small">
                    删除
                  </Button>
                </Popconfirm>
              )}
            </Space>
          </Col>

          <Col>
            <Space size={8}>
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                目标歌手模型
              </Typography.Text>
              <Select
                style={{ width: 210 }}
                placeholder="选择 RVC 48k 模型"
                value={selectedModelId || undefined}
                onChange={setSelectedModelId}
                options={models.map((m) => ({
                  value: m.id,
                  label: `${m.name} (${m.sample_rate / 1000}k${m.index_path ? ' · FAISS' : ''})`,
                }))}
              />
              {activeModel?.profile?.midi_percentiles?.p50 && (
                <Tag color="cyan" style={{ margin: 0 }}>
                  舒适音域 MIDI {Math.round(activeModel.profile.midi_percentiles.p15 ?? 55)}–
                  {Math.round(activeModel.profile.midi_percentiles.p85 ?? 72)}
                </Tag>
              )}
            </Space>
          </Col>
        </Row>
      </Card>

      {/* Active Job Live Progress Strip */}
      {activeJob && (activeJob.status === 'running' || activeJob.status === 'pending' || activeJob.status === 'failed') && (
        <Card className="studio-panel" size="small" bodyStyle={{ padding: '10px 16px' }}>
          <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 4 }}>
            <Space>
              <Tag color={activeJob.status === 'failed' ? 'red' : 'processing'}>{activeJob.stage}</Tag>
              <Typography.Text style={{ fontSize: 13 }}>
                {activeJob.logs?.[activeJob.logs.length - 1]?.message || '正在执行算力任务...'}
              </Typography.Text>
            </Space>
            {(activeJob.status === 'running' || activeJob.status === 'pending') && (
              <Button size="small" danger onClick={() => void v2Api.cancelJob(activeJob.id)}>
                停止任务
              </Button>
            )}
          </Space>
          <Progress
            percent={Math.round(activeJob.progress)}
            size="small"
            status={activeJob.status === 'failed' ? 'exception' : 'active'}
          />
          {activeJob.error && <Alert type="error" message={activeJob.error} style={{ marginTop: 8 }} />}
        </Card>
      )}

      {!project ? (
        <Card className="studio-panel" style={{ padding: '40px 0' }}>
          <Empty description="请先在上方新建或选择一个翻唱工程">
            <Button type="primary" onClick={() => void handleCreateProject()}>
              立即新建第一个工程
            </Button>
          </Empty>
        </Card>
      ) : (
        <>
          {/* 4-Step Studio Pipeline Stepper */}
          <Card className="studio-panel step-pill-bar" size="small" bodyStyle={{ padding: '14px 20px' }}>
            <Steps
              current={step}
              onChange={setStep}
              size="small"
              items={[
                {
                  title: '1. 素材与三段分离',
                  description: hasStems ? '已完成 5 轨分离' : hasSource ? '已上传原曲' : '等待上传',
                  status: step === 0 ? 'process' : hasStems ? 'finish' : 'wait',
                },
                {
                  title: '2. 定调与翻唱模式',
                  description: hasVocal ? '人声已转换' : '直接翻唱 / 扒谱改词',
                  status: step === 1 ? 'process' : hasVocal || hasScore ? 'finish' : 'wait',
                },
                {
                  title: '3. 改词与音高精修',
                  description: hasScore ? `${score?.phrases.length} 句可编辑` : '可选 · ACE 互通',
                  status: step === 2 ? 'process' : hasScore ? 'finish' : 'wait',
                },
                {
                  title: '4. 棚级混音与母带',
                  description: hasMaster ? '母带已导出' : 'EQ / 压缩 / 混响 / 响度',
                  status: step === 3 ? 'process' : hasMaster ? 'finish' : 'wait',
                },
              ]}
            />
          </Card>

          {/* STEP 1: Source Upload & 3-Stage Separation OR Direct Stems / ACE Vocal Import */}
          {step === 0 && (
            <Row gutter={16}>
              <Col xs={24} lg={10}>
                <Card
                  className="studio-panel"
                  title="导入素材"
                  size="small"
                  extra={
                    <Segmented
                      size="small"
                      value={inputMode}
                      onChange={(v) => setInputMode(v as 'stems' | 'song')}
                      options={[
                        { label: '已有干声/伴奏', value: 'stems' },
                        { label: '整曲三段分离', value: 'song' },
                      ]}
                    />
                  }
                >
                  {inputMode === 'stems' ? (
                    <Space direction="vertical" size={12} style={{ width: '100%' }}>
                      <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                        直接导入你手头已分离好的或 ACE Studio 修过的干声与伴奏，无需再跑三段分离：
                      </Typography.Text>

                      <Upload
                        showUploadList={false}
                        accept=".wav,.flac,.mp3,.m4a"
                        customRequest={async ({ file, onSuccess, onError }) => {
                          try {
                            await v2Api.uploadProjectStem(project.id, 'lead_dry', file as File)
                            message.success('已导入主唱干声 / ACE 干声')
                            await loadProject(project.id)
                            setAudioVersion((v) => v + 1)
                            onSuccess?.({}, new XMLHttpRequest())
                          } catch (err) {
                            message.error(String(err))
                            onError?.(err as Error)
                          }
                        }}
                      >
                        <Button block size="large" type={project.stems?.lead_dry ? 'default' : 'primary'} ghost={!project.stems?.lead_dry}>
                          {project.stems?.lead_dry ? '✓ 已导入主唱干声（点击替换）' : '1. 上传主唱干声 / ACE 修过干声'}
                        </Button>
                      </Upload>

                      <Upload
                        showUploadList={false}
                        accept=".wav,.flac,.mp3,.m4a"
                        customRequest={async ({ file, onSuccess, onError }) => {
                          try {
                            await v2Api.uploadProjectStem(project.id, 'instrumental', file as File)
                            message.success('已导入纯伴奏轨')
                            await loadProject(project.id)
                            setAudioVersion((v) => v + 1)
                            onSuccess?.({}, new XMLHttpRequest())
                          } catch (err) {
                            message.error(String(err))
                            onError?.(err as Error)
                          }
                        }}
                      >
                        <Button block size="large">
                          {project.stems?.instrumental ? '✓ 已导入纯伴奏轨（点击替换）' : '2. 上传纯伴奏轨（混音用）'}
                        </Button>
                      </Upload>

                      <Upload
                        showUploadList={false}
                        accept=".wav,.flac,.mp3,.m4a"
                        customRequest={async ({ file, onSuccess, onError }) => {
                          try {
                            await v2Api.uploadProjectStem(project.id, 'backing_harmonies', file as File)
                            message.success('已导入和声轨')
                            await loadProject(project.id)
                            setAudioVersion((v) => v + 1)
                            onSuccess?.({}, new XMLHttpRequest())
                          } catch (err) {
                            message.error(String(err))
                            onError?.(err as Error)
                          }
                        }}
                      >
                        <Button block>
                          {project.stems?.backing_harmonies ? '✓ 已导入和声轨（点击替换）' : '3. 上传和声轨（可选）'}
                        </Button>
                      </Upload>

                      {hasStems && (
                        <Button type="primary" size="large" block onClick={() => setStep(1)}>
                          分轨已就绪，进入 Step 2 换声 / 改词 →
                        </Button>
                      )}
                    </Space>
                  ) : (
                    <>
                      <Upload.Dragger
                        showUploadList={false}
                        accept=".wav,.flac,.mp3,.m4a"
                        style={{ background: '#0e1525', borderColor: '#273449' }}
                        customRequest={async ({ file, onSuccess, onError }) => {
                          try {
                            await v2Api.uploadProjectSource(project.id, file as File)
                            message.success('原曲已上传')
                            await loadProject(project.id)
                            setAudioVersion((v) => v + 1)
                            onSuccess?.({}, new XMLHttpRequest())
                          } catch (err) {
                            message.error(String(err))
                            onError?.(err as Error)
                          }
                        }}
                      >
                        <p style={{ fontSize: 15, fontWeight: 600, color: '#e2e8f0', margin: '8px 0 4px' }}>
                          拖拽整首歌曲到这里，或点击选择
                        </p>
                        <p style={{ fontSize: 12, color: '#64748b', margin: 0 }}>
                          支持 WAV / FLAC / MP3 / M4A · 自动执行三段高保真分离
                        </p>
                      </Upload.Dragger>

                      <Space direction="vertical" size={10} style={{ width: '100%', marginTop: 14 }}>
                        <Button
                          type="primary"
                          size="large"
                          block
                          disabled={!hasSource}
                          onClick={async () => {
                            const res = await v2Api.separateProject(project.id)
                            setActiveJob(res.job)
                            message.info('已启动三段串行分离（RTX 2060S 显存守卫模式）')
                          }}
                        >
                          执行三段高保真分离（主伴奏 → 去和声 → 去混响）
                        </Button>
                        {hasStems && (
                          <Button block onClick={() => setStep(1)}>
                            进入下一步：定调与翻唱模式 →
                          </Button>
                        )}
                      </Space>
                    </>
                  )}
                </Card>
              </Col>

              <Col xs={24} lg={14}>
                <Card
                  className="studio-panel"
                  title="分轨监听台（HTTP 206 Range 流式加载）"
                  size="small"
                  extra={<Tag color={hasStems ? 'green' : 'default'}>{hasStems ? '分轨就绪' : '待分离'}</Tag>}
                >
                  <Space direction="vertical" size={10} style={{ width: '100%' }}>
                    <RangeAudioPlayer
                      label="原曲音频"
                      accentColor="#94a3b8"
                      src={hasSource ? getProjectAudioUrl(project.id, 'source', audioVersion) : null}
                    />
                    <RangeAudioPlayer
                      label="纯伴奏轨"
                      accentColor="#38bdf8"
                      src={project.stems?.instrumental ? getProjectAudioUrl(project.id, 'instrumental', audioVersion) : null}
                    />
                    <RangeAudioPlayer
                      label="主唱干声"
                      accentColor="#10b981"
                      src={project.stems?.lead_dry ? getProjectAudioUrl(project.id, 'lead_dry', audioVersion) : null}
                    />
                    <RangeAudioPlayer
                      label="原曲和声"
                      accentColor="#a78bfa"
                      src={
                        project.stems?.backing_harmonies
                          ? getProjectAudioUrl(project.id, 'backing_harmonies', audioVersion)
                          : null
                      }
                    />
                  </Space>
                </Card>
              </Col>
            </Row>
          )}

          {/* STEP 2: Smart Pitch & Mode Choice (Direct Cover vs Lyric Rewrite) */}
          {step === 1 && (
            <Row gutter={16}>
              <Col xs={24} lg={12}>
                <Card
                  className="studio-panel"
                  title="方案 A：快速原词翻唱（RVC v2 48k 直接换声）"
                  size="small"
                  extra={<Tag color="green">最常用</Tag>}
                >
                  <Space direction="vertical" size={12} style={{ width: '100%' }}>
                    <Space style={{ width: '100%', justifyContent: 'space-between' }}>
                      <Typography.Text style={{ fontSize: 13 }}>
                        升降调（半音）：<strong>{directPitch > 0 ? `+${directPitch}` : directPitch}</strong>
                      </Typography.Text>
                      <Button size="small" onClick={() => void handleSmartPitch()} disabled={!hasScore}>
                        一键智能定调
                      </Button>
                    </Space>
                    <Slider
                      min={-12}
                      max={12}
                      value={directPitch}
                      marks={{ '-12': '-12', '-5': '-5', 0: '原调', 5: '+5', 12: '+12' }}
                      onChange={(v) => void handleTransposeChange('transpose_vocal_semitones', v)}
                    />

                    <Row gutter={12}>
                      <Col span={8}>
                        <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                          FAISS 索引占比 ({indexRate.toFixed(2)})
                        </Typography.Text>
                        <Slider min={0} max={1} step={0.05} value={indexRate} onChange={setIndexRate} />
                      </Col>
                      <Col span={8}>
                        <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                          清辅音保护 ({protect.toFixed(2)})
                        </Typography.Text>
                        <Slider min={0} max={0.5} step={0.01} value={protect} onChange={setProtect} />
                      </Col>
                      <Col span={8}>
                        <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                          音量包络混合 ({rmsMixRate.toFixed(2)})
                        </Typography.Text>
                        <Slider min={0} max={1} step={0.05} value={rmsMixRate} onChange={setRmsMixRate} />
                      </Col>
                    </Row>

                    {pitchAdvice && <Alert type="info" showIcon message={pitchAdvice.reason} />}

                    <Button
                      type="primary"
                      size="large"
                      block
                      disabled={!hasStems || !selectedModelId}
                      onClick={() => void handleDirectRvc()}
                    >
                      开始 RVC v2 (48k + FAISS) 换声 →
                    </Button>
                    {!selectedModelId && (
                      <Typography.Text type="warning" style={{ fontSize: 12 }}>
                        提示：请先在「歌手模型库与训练」页面训练或导入一个 48k 模型。
                      </Typography.Text>
                    )}

                    <RangeAudioPlayer
                      label="原主唱干声"
                      accentColor="#94a3b8"
                      src={project.stems?.lead_dry ? getProjectAudioUrl(project.id, 'lead_dry', audioVersion) : null}
                    />
                    <RangeAudioPlayer
                      label="RVC 换声结果"
                      accentColor="#10b981"
                      downloadName={`${project.name}_rvc_48k.wav`}
                      src={
                        project.stems?.rendered_lead_vocal
                          ? getProjectAudioUrl(project.id, 'rendered_lead_vocal', audioVersion)
                          : null
                      }
                    />
                  </Space>
                </Card>
              </Col>

              <Col xs={24} lg={12}>
                <Card
                  className="studio-panel"
                  title="方案 B：改词 / 调音高 / ACE Studio 互通"
                  size="small"
                  extra={
                    <Space size={8}>
                      <Button size="small" onClick={() => setShowKeyConfig((v) => !v)}>
                        {settingsInfo?.has_yaohud_key ? `Key: ${settingsInfo.yaohud_key_preview}` : '配置搜词 Key'}
                      </Button>
                      <Tag color="cyan">进阶精修</Tag>
                    </Space>
                  }
                >
                  <Space direction="vertical" size={10} style={{ width: '100%' }}>
                    {showKeyConfig && (
                      <Space.Compact style={{ width: '100%' }}>
                        <Input.Password
                          size="small"
                          placeholder="输入妖狐 API Key（本地 SQLite 持久化保存）"
                          value={yaohudKeyInput}
                          onChange={(e) => setYaohudKeyInput(e.target.value)}
                        />
                        <Button
                          size="small"
                          type="primary"
                          onClick={async () => {
                            if (!yaohudKeyInput.trim()) return
                            const res = await v2Api.updateSettings({ yaohud_api_key: yaohudKeyInput.trim() })
                            setSettingsInfo(res.settings)
                            setYaohudKeyInput('')
                            setShowKeyConfig(false)
                            message.success('妖狐 API Key 已保存')
                          }}
                        >
                          保存 Key
                        </Button>
                      </Space.Compact>
                    )}

                    <Space.Compact style={{ width: '100%' }}>
                      <Input
                        placeholder="输入歌名/歌手一键拉取官方时间轴 LRC（如：晴天 周杰伦）"
                        value={songQuery}
                        onChange={(e) => setSongQuery(e.target.value)}
                        onPressEnter={async () => {
                          if (!songQuery.trim()) return
                          setSearchingLyrics(true)
                          try {
                            const res = await v2Api.searchLyrics(songQuery.trim(), 'auto')
                            setSongCandidates(res.songs)
                            if (res.songs.length === 0) message.warning('未找到匹配歌曲，可尝试只搜歌名')
                          } catch (err) {
                            message.error(String(err))
                            if (!settingsInfo?.has_yaohud_key) setShowKeyConfig(true)
                          } finally {
                            setSearchingLyrics(false)
                          }
                        }}
                      />
                      <Button
                        loading={searchingLyrics}
                        onClick={async () => {
                          if (!songQuery.trim()) return
                          setSearchingLyrics(true)
                          try {
                            const res = await v2Api.searchLyrics(songQuery.trim(), 'auto')
                            setSongCandidates(res.songs)
                            if (res.songs.length === 0) message.warning('未找到匹配歌曲，可尝试只搜歌名')
                          } catch (err) {
                            message.error(String(err))
                            if (!settingsInfo?.has_yaohud_key) setShowKeyConfig(true)
                          } finally {
                            setSearchingLyrics(false)
                          }
                        }}
                      >
                        搜歌查词
                      </Button>
                    </Space.Compact>

                    {songCandidates.length > 0 && (
                      <div
                        style={{
                          maxHeight: 130,
                          overflowY: 'auto',
                          border: '1px solid #1f2a3d',
                          borderRadius: 8,
                          padding: 6,
                          background: '#0a101b',
                        }}
                      >
                        {songCandidates.slice(0, 6).map((s) => (
                          <div
                            key={`${s.source}-${s.mid}`}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              padding: '4px 6px',
                              borderBottom: '1px solid #141d2e',
                            }}
                          >
                            <Typography.Text ellipsis style={{ fontSize: 12, maxWidth: '72%' }}>
                              [{s.source.toUpperCase()}] {s.title} — {s.singer}
                            </Typography.Text>
                            <Button
                              size="small"
                              type="link"
                              loading={fetchingMid === s.mid}
                              onClick={async () => {
                                setFetchingMid(s.mid)
                                try {
                                  const res = await v2Api.fetchLyrics(s.mid, s.source)
                                  setRawLyricsHint(res.lrc_text)
                                  message.success(`已拉取 ${res.line_count} 句时间轴 LRC，可直接点下方扒谱对齐`)
                                } catch (err) {
                                  message.error(String(err))
                                } finally {
                                  setFetchingMid('')
                                }
                              }}
                            >
                              拉取 LRC
                            </Button>
                          </div>
                        ))}
                      </div>
                    )}

                    <Input.TextArea
                      rows={4}
                      placeholder="支持直接粘贴带 [00:28.97] 时间轴的 LRC 或纯文本歌词（每行一句）；留空则自动语音识别..."
                      value={rawLyricsHint}
                      onChange={(e) => setRawLyricsHint(e.target.value)}
                    />
                    <Space style={{ width: '100%' }}>
                      <Button
                        type="primary"
                        ghost
                        disabled={!hasStems && !hasSource}
                        onClick={async () => {
                          const res = await v2Api.transcribeProject(project.id, rawLyricsHint)
                          setActiveJob(res.job)
                          message.info('已启动原曲扒谱与字音对齐（支持 LRC 时间轴精确分句）')
                        }}
                      >
                        执行原曲扒谱与字音对齐
                      </Button>
                      {hasScore && (
                        <Button onClick={() => setStep(2)}>直接进入改词工作台 →</Button>
                      )}
                    </Space>
                  </Space>
                </Card>
              </Col>
            </Row>
          )}

          {/* STEP 3: Zero-Theory Lyric Reflow & Scale-Locked Pitch Roll + ACE Bridge */}
          {step === 2 && (
            <Space direction="vertical" size={14} style={{ width: '100%' }}>
              <Collapse
                className="studio-panel"
                size="small"
                items={[
                  {
                    key: 'ace',
                    label: 'ACE Studio 双向互通桥 & 伴奏升降调设置',
                    children: (
                      <Row gutter={16} align="middle">
                        <Col xs={24} md={10}>
                          <Typography.Text style={{ fontSize: 12 }}>
                            伴奏同步移调：{score?.transpose_inst_semitones ?? 0} 半音（建议 -5 ~ +5）
                          </Typography.Text>
                          <Slider
                            min={-5}
                            max={5}
                            value={score?.transpose_inst_semitones ?? 0}
                            onChange={(v) => void handleTransposeChange('transpose_inst_semitones', v)}
                          />
                        </Col>
                        <Col xs={24} md={14}>
                          <Space wrap>
                            <Button
                              href={v2Api.exportMidiUrl(project.id)}
                              target="_blank"
                              disabled={!hasScore}
                            >
                              导出 UTF-8 中文歌词 .mid
                            </Button>
                            <Button
                              href={v2Api.exportAceBundleUrl(project.id)}
                              target="_blank"
                              disabled={!hasScore}
                            >
                              打包导出 ACE (.mid + 变调伴奏)
                            </Button>
                            <Upload
                              showUploadList={false}
                              accept=".mid,.midi"
                              customRequest={async ({ file, onSuccess, onError }) => {
                                try {
                                  const res = await v2Api.importMidi(project.id, file as File)
                                  setScore(res.score)
                                  message.success('已导入 ACE Studio .mid')
                                  onSuccess?.({}, new XMLHttpRequest())
                                } catch (err) {
                                  message.error(String(err))
                                  onError?.(err as Error)
                                }
                              }}
                            >
                              <Button>导入 .mid</Button>
                            </Upload>
                            <Upload
                              showUploadList={false}
                              accept=".wav,.flac"
                              customRequest={async ({ file, onSuccess, onError }) => {
                                try {
                                  await v2Api.importAceVocal(project.id, file as File)
                                  message.success('已导入 ACE 导唱干声，可直接套模或混音')
                                  await loadProject(project.id)
                                  setAudioVersion((v) => v + 1)
                                  onSuccess?.({}, new XMLHttpRequest())
                                } catch (err) {
                                  message.error(String(err))
                                  onError?.(err as Error)
                                }
                              }}
                            >
                              <Button type="primary" ghost>
                                拖回 ACE 导唱干声 (.wav)
                              </Button>
                            </Upload>
                          </Space>
                        </Col>
                      </Row>
                    ),
                  },
                ]}
              />

              {hasScore && score ? (
                <Row gutter={16}>
                  <Col xs={24} lg={9}>
                    <Card
                      className="studio-panel"
                      size="small"
                      title="分句字幕式改词（支持任意增减字）"
                      extra={
                        <Button size="small" type="primary" onClick={() => void handleRenderPhrase()}>
                          全曲增量渲染
                        </Button>
                      }
                    >
                      <Space direction="vertical" size={8} style={{ width: '100%', maxHeight: 520, overflowY: 'auto' }}>
                        {score.phrases.map((phr) => {
                          const isSel = phr.id === selectedPhraseId
                          return (
                            <div
                              key={phr.id}
                              ref={(el) => {
                                phraseRefs.current[phr.id] = el
                              }}
                              className={`phrase-card ${isSel ? 'phrase-card-active' : ''}`}
                              onClick={() => setSelectedPhraseId(phr.id)}
                            >
                              <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 6 }}>
                                <Typography.Text strong style={{ fontSize: 12 }}>
                                  第 {phr.index + 1} 句 · {phr.start.toFixed(1)}s–{phr.end.toFixed(1)}s
                                </Typography.Text>
                                <Tag
                                  color={phr.dirty ? 'orange' : phr.rendered_wav ? 'green' : 'default'}
                                  style={{ margin: 0 }}
                                >
                                  {phr.dirty ? '待重渲染' : phr.rendered_wav ? '缓存命中' : '未渲染'}
                                </Tag>
                              </Space>
                              <Input
                                size="small"
                                value={lyricDrafts[phr.id] ?? phr.new_lyrics}
                                onFocus={() => setSelectedPhraseId(phr.id)}
                                onChange={(e) =>
                                  setLyricDrafts((prev) => ({ ...prev, [phr.id]: e.target.value }))
                                }
                                onPressEnter={() => void handleReflow(phr.id)}
                                placeholder="输入新歌词（字数可增减）"
                              />
                              <Space style={{ marginTop: 8, width: '100%', justifyContent: 'space-between' }} size={6}>
                                <Space size={6}>
                                  <Button
                                    size="small"
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      void handleReflow(phr.id)
                                    }}
                                  >
                                    自动排音
                                  </Button>
                                  <Button
                                    size="small"
                                    type="primary"
                                    ghost
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      setSelectedPhraseId(phr.id)
                                      void handleRenderPhrase([phr.id])
                                    }}
                                  >
                                    单句试听渲染
                                  </Button>
                                </Space>
                                <Button
                                  size="small"
                                  type="text"
                                  danger
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    void handleDeletePhrase(phr.id)
                                  }}
                                >
                                  删除
                                </Button>
                              </Space>
                            </div>
                          )
                        })}
                      </Space>
                    </Card>
                  </Col>

                  <Col xs={24} lg={15}>
                    <Card
                      className="studio-panel"
                      size="small"
                      title={
                        <Space>
                          <span>汉字音高条编辑器</span>
                          <Tag color="cyan">
                            调式: {score.detected_key?.root ?? 'C'} {score.detected_key?.mode ?? 'major'}
                          </Tag>
                        </Space>
                      }
                      extra={
                        <Space size={10}>
                          <Space size={6}>
                            <Typography.Text style={{ fontSize: 12 }}>调内防跑调 (Scale Lock)</Typography.Text>
                            <Switch checked={scaleLock} onChange={setScaleLock} />
                          </Space>
                          <Button
                            size="small"
                            onClick={async () => {
                              await v2Api.saveScore(project.id, score)
                              message.success('乐谱修改已保存')
                            }}
                          >
                            保存
                          </Button>
                        </Space>
                      }
                    >
                      <Typography.Text type="secondary" style={{ fontSize: 12, display: 'block', marginBottom: 8 }}>
                        上下拖动绿/蓝色汉字块即可改音高（绿色=实字，蓝色=连音拖腔，金色线=原唱 RMVPE 参考）；按住 Alt 可临时微调调外半音。
                      </Typography.Text>
                      <PitchRollCanvas
                        score={score}
                        selectedPhraseId={selectedPhraseId}
                        scaleLock={scaleLock}
                        onNotePitchChange={handleNotePitchChange}
                      />

                      {activePhrase && (
                        <div style={{ marginTop: 12 }}>
                          <Space direction="vertical" size={8} style={{ width: '100%' }}>
                            <Space style={{ width: '100%', justifyContent: 'space-between' }}>
                              <Typography.Text strong style={{ fontSize: 12, color: '#94a3b8' }}>
                                第 {activePhrase.index + 1} 句 A/B 对比试听（{activePhrase.start.toFixed(1)}s–{activePhrase.end.toFixed(1)}s）
                              </Typography.Text>
                              <Button
                                size="small"
                                type="primary"
                                onClick={() => void handleRenderPhrase([activePhrase.id])}
                              >
                                {activePhrase.rendered_wav ? '重新渲染本句' : '立即生成改词试听'}
                              </Button>
                            </Space>
                            <RangeAudioPlayer
                              label="原唱该句参考"
                              accentColor="#94a3b8"
                              src={
                                hasStems || hasSource
                                  ? getPhraseOrigAudioUrl(project.id, activePhrase.start, activePhrase.end, audioVersion)
                                  : null
                              }
                            />
                            <RangeAudioPlayer
                              label="改词合成试听"
                              accentColor="#22d3ee"
                              src={
                                activePhrase.rendered_wav
                                  ? getAudioStreamUrl(activePhrase.rendered_wav, audioVersion)
                                  : null
                              }
                              defaultLoop
                            />
                          </Space>
                        </div>
                      )}

                      {daoziWarnings.length > 0 && (
                        <Alert
                          style={{ marginTop: 10 }}
                          type="warning"
                          showIcon
                          message={`检测到 ${daoziWarnings.length} 处潜在倒字，建议微调对应汉字音高`}
                          description={daoziWarnings.map((w) => `「${w.char}」${w.reason}`).join('；')}
                        />
                      )}
                    </Card>
                  </Col>
                </Row>
              ) : (
                <Card className="studio-panel">
                  <Empty description="当前工程尚未扒谱，请先在 Step 2 执行原曲扒谱或导入 ACE Studio .mid">
                    <Button type="primary" onClick={() => setStep(1)}>
                      返回 Step 2 扒谱
                    </Button>
                  </Empty>
                </Card>
              )}
            </Space>
          )}

          {/* STEP 4: Studio Auto-Mix & Mastering */}
          {step === 3 && (
            <Row gutter={16}>
              <Col xs={24} lg={10}>
                <Card className="studio-panel" title="棚级自动混音与母带参数" size="small">
                  <Space direction="vertical" size={14} style={{ width: '100%' }}>
                    <Row gutter={12}>
                      <Col span={12}>
                        <Typography.Text style={{ fontSize: 12, color: '#cbd5e1' }}>
                          人声音量增益：<strong>{vocalGainDb > 0 ? `+${vocalGainDb}` : vocalGainDb} dB</strong>
                        </Typography.Text>
                        <Slider min={-12} max={12} step={0.5} value={vocalGainDb} onChange={setVocalGainDb} />
                      </Col>
                      <Col span={12}>
                        <Typography.Text style={{ fontSize: 12, color: '#cbd5e1' }}>
                          伴奏音量增益：<strong>{instGainDb > 0 ? `+${instGainDb}` : instGainDb} dB</strong>
                        </Typography.Text>
                        <Slider min={-12} max={12} step={0.5} value={instGainDb} onChange={setInstGainDb} />
                      </Col>
                    </Row>

                    <Row gutter={12}>
                      <Col span={12}>
                        <Typography.Text style={{ fontSize: 12, color: '#cbd5e1' }}>
                          板式混响湿度：<strong>{Math.round(reverbWet * 100)}%</strong>
                        </Typography.Text>
                        <Slider min={0} max={0.5} step={0.02} value={reverbWet} onChange={setReverbWet} />
                      </Col>
                      <Col span={12}>
                        <Typography.Text style={{ fontSize: 12, color: '#cbd5e1' }}>
                          伴奏移调：
                          <strong>
                            {(score ? (score.transpose_inst_semitones ?? instTranspose) : instTranspose) > 0
                              ? `+${score ? (score.transpose_inst_semitones ?? instTranspose) : instTranspose}`
                              : score
                                ? (score.transpose_inst_semitones ?? instTranspose)
                                : instTranspose}{' '}
                            半音
                          </strong>
                        </Typography.Text>
                        <Slider
                          min={-5}
                          max={5}
                          step={1}
                          value={score ? (score.transpose_inst_semitones ?? instTranspose) : instTranspose}
                          onChange={(v) => void handleTransposeChange('transpose_inst_semitones', v)}
                        />
                      </Col>
                    </Row>

                    <div>
                      <Typography.Text style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 6 }}>
                        母带响度标准（pyloudnorm + -1.0 dBFS 真峰值限制）
                      </Typography.Text>
                      <Segmented
                        block
                        value={loudnessPreset}
                        onChange={(v) => setLoudnessPreset(v as 'hot' | 'streaming')}
                        options={[
                          { label: '流媒体标准 (-14.0 LUFS)', value: 'streaming' },
                          { label: '短视频热歌 (-10.5 LUFS)', value: 'hot' },
                        ]}
                      />
                    </div>

                    <div>
                      <Typography.Text style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 6 }}>
                        原曲和声混回策略
                      </Typography.Text>
                      <Segmented
                        block
                        value={harmonyMode}
                        onChange={(v) => setHarmonyMode(v as 'auto' | 'keep' | 'mute')}
                        options={[
                          { label: '智能 (同性混回/跨性静音)', value: 'auto' },
                          { label: '保留 (-5dB)', value: 'keep' },
                          { label: '静音', value: 'mute' },
                        ]}
                      />
                    </div>

                    {!project.stems?.instrumental && (
                      <Alert
                        type="warning"
                        showIcon
                        message="当前未导入伴奏轨"
                        description={
                          <Space direction="vertical" size={6}>
                            <span style={{ fontSize: 12 }}>
                              不传伴奏将只导出经过 EQ/压缩/混响精修的纯人声母带；建议顺便补充伴奏：
                            </span>
                            <Upload
                              showUploadList={false}
                              accept=".wav,.flac,.mp3,.m4a"
                              customRequest={async ({ file, onSuccess, onError }) => {
                                try {
                                  await v2Api.uploadProjectStem(project.id, 'instrumental', file as File)
                                  message.success('已补充伴奏轨')
                                  await loadProject(project.id)
                                  setAudioVersion((v) => v + 1)
                                  onSuccess?.({}, new XMLHttpRequest())
                                } catch (err) {
                                  message.error(String(err))
                                  onError?.(err as Error)
                                }
                              }}
                            >
                              <Button size="small" type="primary" ghost>
                                补充上传伴奏轨 (.wav/.mp3/.flac)
                              </Button>
                            </Upload>
                          </Space>
                        }
                      />
                    )}

                    <Button
                      type="primary"
                      size="large"
                      block
                      disabled={!hasStems && !hasVocal}
                      onClick={async () => {
                        try {
                          const res = await v2Api.autoMix(project.id, {
                            loudness_preset: loudnessPreset,
                            harmony_mode: harmonyMode,
                            reverb_wet: reverbWet,
                            vocal_gain_db: vocalGainDb,
                            inst_gain_db: instGainDb,
                            transpose_inst_semitones: score
                              ? (score.transpose_inst_semitones ?? instTranspose)
                              : instTranspose,
                          })
                          setActiveJob(res.job)
                          message.info(
                            project.stems?.instrumental
                              ? '已启动人声+伴奏棚级混音母带'
                              : '已启动纯人声棚级精修与母带标准化',
                          )
                        } catch (err) {
                          message.error(String(err))
                        }
                      }}
                    >
                      {project.stems?.instrumental ? '一键混音合成 48kHz 成品母带' : '一键生成 48kHz 精修人声母带'}
                    </Button>
                  </Space>
                </Card>
              </Col>

              <Col xs={24} lg={14}>
                <Card
                  className="studio-panel"
                  title="成品母带 A/B 对比试听与导出"
                  size="small"
                  extra={
                    hasMaster && (
                      <Tag color="green" style={{ margin: 0 }}>
                        48kHz 母带就绪
                      </Tag>
                    )
                  }
                >
                  <Space direction="vertical" size={10} style={{ width: '100%' }}>
                    <RangeAudioPlayer
                      label="最终母带成品"
                      accentColor="#10b981"
                      downloadName={`${project.name}_final_48k.wav`}
                      src={hasMaster ? getProjectAudioUrl(project.id, 'final', audioVersion) : null}
                    />
                    <RangeAudioPlayer
                      label="转换后主唱轨"
                      accentColor="#22d3ee"
                      downloadName={`${project.name}_vocal_48k.wav`}
                      src={
                        project.stems?.rendered_lead_vocal
                          ? getProjectAudioUrl(project.id, 'rendered_lead_vocal', audioVersion)
                          : project.stems?.ace_guide_vocal
                            ? getProjectAudioUrl(project.id, 'ace_guide_vocal', audioVersion)
                            : null
                      }
                    />
                    <RangeAudioPlayer
                      label="原曲对照"
                      accentColor="#94a3b8"
                      src={hasSource ? getProjectAudioUrl(project.id, 'source', audioVersion) : null}
                    />
                  </Space>
                </Card>
              </Col>
            </Row>
          )}
        </>
      )}
    </Space>
  )
}
