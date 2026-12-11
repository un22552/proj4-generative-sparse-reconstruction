def prepare(scene):
    assert scene=='dl3dv-2'
    ref=ARCHIVE/'dl3dv_paper3_teacache_seed42/off'
    orig=read(ref/scene/'protocol.json')
    run=archive(scene)
    config=read(run/'protocol.json')
    src=config['source']
    assert sha(run/'protocol.json')==orig['protocol_sha']
    assert sha(run/'split_lock.json')==orig['split_sha']
    assert sha(config['source_data'])==orig['train_cameras_sha']
    assert sha(src['model']['path'])==orig['source_sha']
    assert not set(src['names']).intersection(read(run/'split_lock.json')['test'])
    assert sha(OUT/'train.py')==orig['training_program_sha']
    design=read(OUT/'design.json')
    for key in ['segments','seed','total','round1']:
        assert design[key]==read(ref/'design.json')[key]
    folder=OUT/scene
    assert sha(folder/'schedule.npy')==orig['schedule_sha']
    assert np.array_equal(np.load(folder/'schedule.npy'),generate_schedule(len(src['names']),design))
    targets=read(OUT/'target_lock.json')
    for sid in design['segments']:
        z=run/'segments'/sid
        assert sha(z/'trajectory.npz')==orig['segments'][sid]['pose_sha']
        assert sha(run/'active'/(sid+'.npz'))==orig['segments'][sid]['mask_sha']
        assert sha(OUT/'segments'/sid/'targets.npz')==targets[sid]
        assert sha(z/'native/024.png')==read(z/'input_audit.json')['native_hash'][24]
    report=dict(original_protocol_sha=sha(ref/scene/'protocol.json'),source_sha=orig['source_sha'],schedule_sha=orig['schedule_sha'],actual_target_hashes=targets,training_program_sha=sha(OUT/'train.py'),shared_program_sha=sha(Path(__file__)),design_sha=sha(OUT/'design.json'),fixed_only=True)
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==report
    else:write(folder/'protocol.json',report)
    return report
