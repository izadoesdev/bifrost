package warp

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/bytedance/sonic"
	"github.com/maximhq/bifrost/framework/configstore"
	"github.com/maximhq/bifrost/framework/configstore/tables"
	"github.com/maximhq/bifrost/framework/vectorstore"
)

// Warp keeps its log index in one of the vector stores config.json configures, chosen by
// name in its settings (TableWarpConfig.VectorStore; "" is the primary vector_store). The
// choice is part of the configuration row every part of Warp reads before it touches a
// vector, so each read follows it: the service holds one vectorstore.Switchable that the
// indexer, the searcher, topics and the sweeps all use, and a read that finds a different
// choice than the one held swaps the store under them. A change saved on one node reaches
// the others with their next read. A choice that names no configured store, or one that
// could not be reached at startup, leaves Warp with no store, never another one.

// VectorStoreResolver finds the vector stores config.json configures; *vectorstore.Registry is one.
type VectorStoreResolver interface {
	Get(name string) (*vectorstore.NamedStore, bool)
	Primary() *vectorstore.NamedStore
}

// WithVectorStores lets Warp keep its log index in any configured store, chosen in its
// settings. Without it, Warp uses the store WithVectorStore gives it and offers no choice.
func WithVectorStores(stores VectorStoreResolver) Option {
	return func(s *Service) { s.vectorStores = stores }
}

// VectorStoreUnavailableError is ErrNoVectorStore for a chosen store Warp cannot use.
type VectorStoreUnavailableError struct {
	Name   string
	Reason string // "is not configured in config.json", "could not be reached at startup", ...
}

func (e *VectorStoreUnavailableError) Error() string {
	return fmt.Sprintf("Warp's vector store %q %s", e.Name, e.Reason)
}

func (e *VectorStoreUnavailableError) Unwrap() error { return ErrNoVectorStore }

// ConnectedVectorStore is the store Warp's log index is kept in, as the settings page shows it.
type ConnectedVectorStore struct {
	Name    string `json:"name"`
	Type    string `json:"type"`
	Primary bool   `json:"primary"`
}

// vectorSelection is the store Warp uses now: the name as stored ("" is the primary) and
// what it resolves to, nil when it names no configured store.
type vectorSelection struct {
	name  string
	entry *vectorstore.NamedStore
}

// store is the open connection the selection reaches, or nil.
func (v *vectorSelection) store() vectorstore.VectorStore {
	if v == nil || v.entry == nil || v.entry.Status != vectorstore.StoreConnected {
		return nil
	}
	return v.entry.Store
}

// resolveSelection finds what a stored name reaches.
func (s *Service) resolveSelection(name string) *vectorSelection {
	selection := &vectorSelection{name: name}
	if s.vectorStores == nil {
		return selection
	}
	if name == "" {
		selection.entry = s.vectorStores.Primary()
	} else if entry, ok := s.vectorStores.Get(name); ok {
		selection.entry = entry
	}
	return selection
}

// followVectorStore makes Warp use the store a configuration row chooses, if it is not the
// one in use. It runs on every read of the row: the check is one atomic load and a string
// comparison.
func (s *Service) followVectorStore(row *tables.TableWarpConfig) {
	if s.vectorSlot == nil {
		return
	}
	name := ""
	if row != nil {
		name = row.VectorStore
	}
	if current := s.selection.Load(); current != nil && current.name == name {
		return
	}
	// The store and the choice that names it change together: two reads choosing different
	// stores must not leave the choice naming one while calls reach the other, since the
	// check above would then never correct it. A read of an older row can still move the
	// choice back briefly; the next read of the row moves it again.
	s.selectionMu.Lock()
	defer s.selectionMu.Unlock()
	if current := s.selection.Load(); current != nil && current.name == name {
		return
	}
	next := s.resolveSelection(name)
	s.vectorSlot.Swap(next.store())
	s.selection.Store(next)
	if next.store() == nil {
		s.warnf("%v; Warp is unavailable until it is fixed", s.unavailableVectorStore(next))
		return
	}
	s.infof("Warp's log index is now kept in vector store %q", next.entry.Name)
}

// currentVectorStore is the store Warp reads and writes now, or nil.
func (s *Service) currentVectorStore() vectorstore.VectorStore {
	if s.vectorSlot != nil {
		return s.vectorSlot.Current()
	}
	return s.vectorStore
}

// hasVectorStore reports whether Warp has a store to keep its index in now.
func (s *Service) hasVectorStore() bool {
	return s.currentVectorStore() != nil
}

// noVectorStore is the error for having no store: which chosen store is unavailable and why,
// when there is one to name.
func (s *Service) noVectorStore() error {
	if s.vectorSlot == nil {
		return ErrNoVectorStore
	}
	return s.unavailableVectorStore(s.selection.Load())
}

func (s *Service) unavailableVectorStore(selection *vectorSelection) error {
	if selection == nil {
		return ErrNoVectorStore
	}
	if selection.entry == nil {
		if selection.name == "" {
			return ErrNoVectorStore // no vector_store in config.json
		}
		return &VectorStoreUnavailableError{Name: selection.name, Reason: "is not configured in config.json"}
	}
	switch selection.entry.Status {
	case vectorstore.StoreFailed:
		return &VectorStoreUnavailableError{Name: selection.entry.Name, Reason: "could not be reached at startup"}
	case vectorstore.StoreDisabled:
		return &VectorStoreUnavailableError{Name: selection.entry.Name, Reason: "is disabled in config.json"}
	}
	return ErrNoVectorStore
}

// connectedVectorStore is the store in use, for the settings view; nil when there is none.
func (s *Service) connectedVectorStore() *ConnectedVectorStore {
	if s.vectorSlot == nil {
		return nil
	}
	selection := s.selection.Load()
	if selection.store() == nil {
		return nil
	}
	return &ConnectedVectorStore{Name: selection.entry.Name, Type: string(selection.entry.Type), Primary: selection.entry.Primary}
}

// vectorStoreError is why Warp has no store, for the settings view; "" while it has one or
// when nothing more specific than "none" can be said.
func (s *Service) vectorStoreError() string {
	if s.hasVectorStore() || s.vectorSlot == nil {
		return ""
	}
	if err := s.noVectorStore(); err != ErrNoVectorStore {
		return err.Error()
	}
	return ""
}

// currentVectorStoreID identifies the data Warp's index is in now, for backfill checkpoints;
// "" with no choice of stores, as before stores were named.
func (s *Service) currentVectorStoreID() string {
	if s.vectorSlot == nil {
		return ""
	}
	if selection := s.selection.Load(); selection != nil && selection.entry != nil {
		return selection.entry.ID
	}
	return ""
}

// checkpointIsForThisStore reports whether a backfill checkpoint was written for the store
// Warp indexes into now. A checkpoint from before stores were named names none, and was
// written for the primary store.
func (s *Service) checkpointIsForThisStore(vectorStore string) bool {
	if s.vectorSlot == nil {
		return vectorStore == ""
	}
	selection := s.selection.Load()
	if selection == nil || selection.entry == nil {
		return false
	}
	if vectorStore == "" {
		return selection.entry.Primary
	}
	return vectorStore == selection.entry.ID
}

// vectorTarget is one store holding Warp's vectors, and its name for its retention.
type vectorTarget struct {
	name  string
	store vectorstore.VectorStore
}

// vectorTargets is every store holding Warp's vectors that can be reached now: the one in use
// and those it used before, which keep what was indexed there. Log deletes, retention and the
// storage limit reach all of them, so moving the index never strands a deleted log's vector.
// A store reached under two names is listed once.
func (s *Service) vectorTargets(row *tables.TableWarpConfig) []vectorTarget {
	if s.vectorSlot == nil {
		if s.vectorStore == nil {
			return nil
		}
		return []vectorTarget{{store: s.vectorStore}}
	}
	names := []string{""}
	if row != nil {
		names = append([]string{row.VectorStore}, previousVectorStores(row)...)
	}
	var targets []vectorTarget
	var seen []string
	for _, name := range names {
		selection := s.resolveSelection(name)
		store := selection.store()
		if store == nil || slices.Contains(seen, selection.entry.ID) {
			continue
		}
		seen = append(seen, selection.entry.ID)
		targets = append(targets, vectorTarget{name: selection.entry.Name, store: store})
	}
	return targets
}

// hasUnreachableVectorStore reports whether a store holding Warp's vectors is configured but
// cannot be reached now (it failed at startup, or is disabled): a log deleted meanwhile still
// has its vector there, so the delete stays queued until the store can be reached. A store no
// longer configured at all cannot be reached by any later pass either, and does not count.
func (s *Service) hasUnreachableVectorStore(row *tables.TableWarpConfig) bool {
	if s.vectorSlot == nil || row == nil {
		return false
	}
	for _, name := range append([]string{row.VectorStore}, previousVectorStores(row)...) {
		if selection := s.resolveSelection(name); selection.entry != nil && selection.store() == nil {
			return true
		}
	}
	return false
}

// reopenWarpNamespace opens Warp's namespace on a store the index moved away from, where nothing
// is indexed any more to open it: an embedded Chromem store cannot count or filter a namespace
// this process has not opened, so after a restart its vectors would escape retention and the
// storage limit. A store without the namespace is left alone rather than given an empty one.
func reopenWarpNamespace(ctx context.Context, store vectorstore.VectorStore, namespace string, dimension int) error {
	existing, err := store.ListNamespaces(ctx, namespace)
	if err != nil {
		return err
	}
	if !slices.Contains(existing, namespace) {
		return nil
	}
	_, err = ensureWarpNamespace(ctx, store, namespace, dimension)
	return err
}

// previousVectorStores decodes the stores the index was kept in before; a value that does not
// decode is none.
func previousVectorStores(row *tables.TableWarpConfig) []string {
	if row == nil || row.PreviousVectorStores == nil || *row.PreviousVectorStores == "" {
		return nil
	}
	var names []string
	if err := sonic.UnmarshalString(*row.PreviousVectorStores, &names); err != nil {
		return nil
	}
	return names
}

// movedVectorStores is the previous stores after a move from one store to another: the one
// left joins them, and the one moved to leaves them, since it is in use again.
func movedVectorStores(previous []string, from, to string) []string {
	out := make([]string, 0, len(previous)+1)
	for _, name := range append(previous, from) {
		if name != to && !slices.Contains(out, name) {
			out = append(out, name)
		}
	}
	return out
}

// warpConfigMerger is a config store that writes the Warp row with a merge from the row as stored
// at write time, under a lock (configstore.RDBConfigStore.UpsertWarpConfigMerging).
type warpConfigMerger interface {
	UpsertWarpConfigMerging(ctx context.Context, config *tables.TableWarpConfig, merge func(stored *tables.TableWarpConfig) error) error
}

// upsertWarpConfig writes a save's row, recording the stores the index was kept in before from
// the row the write replaces: the one left joins them when the index moves, and the one moved to
// leaves them. Derived at write time, under the store's lock where it has one, so overlapping
// saves cannot drop a store from the list and leave its vectors out of log deletes and retention.
func (s *Service) upsertWarpConfig(ctx context.Context, row *tables.TableWarpConfig) error {
	merge := func(stored *tables.TableWarpConfig) error {
		previous := previousVectorStores(stored)
		if stored != nil && stored.VectorStore != row.VectorStore {
			previous = movedVectorStores(previous, stored.VectorStore, row.VectorStore)
		} else {
			previous = slices.DeleteFunc(previous, func(name string) bool { return name == row.VectorStore })
		}
		row.PreviousVectorStores = nil
		if len(previous) > 0 {
			encoded, err := sonic.MarshalString(previous)
			if err != nil {
				return err
			}
			row.PreviousVectorStores = &encoded
		}
		return nil
	}
	store := s.store
	if following, ok := store.(*selectionFollowingStore); ok {
		store = following.WarpStore
	}
	if merger, ok := store.(warpConfigMerger); ok {
		return merger.UpsertWarpConfigMerging(ctx, row, merge)
	}
	// A store without a lock: read the row again right before the write, which narrows the window.
	stored, err := store.GetWarpConfig(ctx)
	if err != nil {
		return err
	}
	if err := merge(stored); err != nil {
		return err
	}
	return store.UpsertWarpConfig(ctx, row)
}

// targetVectorStore resolves a choice a save asks for, refusing one Warp could not use.
func (s *Service) targetVectorStore(name string) (*vectorSelection, error) {
	name = strings.TrimSpace(name)
	if s.vectorSlot == nil {
		if name != "" {
			return nil, fmt.Errorf("%w: vector_store %q: this deployment has no named vector stores to choose from", ErrInvalidConfig, name)
		}
		return &vectorSelection{}, nil
	}
	target := s.resolveSelection(name)
	if name != "" && target.entry == nil {
		return nil, fmt.Errorf("%w: vector_store %q is not configured in config.json", ErrInvalidConfig, name)
	}
	return target, nil
}

// selectionFollowingStore is the config store Warp's parts read through: every read of the
// configuration row makes Warp follow the store it chooses.
type selectionFollowingStore struct {
	configstore.WarpStore
	follow func(*tables.TableWarpConfig)
}

func (f *selectionFollowingStore) GetWarpConfig(ctx context.Context) (*tables.TableWarpConfig, error) {
	row, err := f.WarpStore.GetWarpConfig(ctx)
	if err == nil {
		f.follow(row)
	}
	return row, err
}
